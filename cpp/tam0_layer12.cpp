// Tam 0 Layer 1-2 C++17 port. Mirrors layer12_hardware_faults.py exactly.
#include "tam0_layer12.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>

namespace tam0 {

bool Faults::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::int32_t np_ = 0;
    in.read(reinterpret_cast<char*>(&np_), 4);
    n_prone = np_;
    auto rd = [&](auto& v, std::size_t n) { v.resize(n); in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(v[0]))); };
    rd(prone, static_cast<std::size_t>(n_prone));
    rd(jitter, std::size_t(N_STEPS) * N_NODES);
    rd(active, std::size_t(N_STEPS) * n_prone);
    rd(slow, std::size_t(N_STEPS) * n_prone);
    rd(flaps, std::size_t(N_STEPS) * N_LINKS);
    rd(flap_timeout, std::size_t(N_STEPS) * N_LINKS);
    rd(recovery_jit, std::size_t(N_STEPS) * N_LINKS);
    rd(droop_u, std::size_t(N_STEPS) * 2 * 64);
    rd(fp, std::size_t(N_STEPS) * N_NODES);
    return static_cast<bool>(in);
}

bool SimResult::operator==(const SimResult& o) const {
    return power_ripple_peak_to_peak_kw == o.power_ripple_peak_to_peak_kw &&
           max_slew_kw_per_ms == o.max_slew_kw_per_ms && p99_slew_kw_per_ms == o.p99_slew_kw_per_ms &&
           droop_induced_slowdown_events == o.droop_induced_slowdown_events &&
           fault_isolation_time_mean_us == o.fault_isolation_time_mean_us &&
           fault_isolation_time_p99_us == o.fault_isolation_time_p99_us &&
           total_time_ms == o.total_time_ms && straggler_events == o.straggler_events &&
           flappy_link_events == o.flappy_link_events &&
           false_positive_isolations == o.false_positive_isolations &&
           effective_throughput_pct_ideal == o.effective_throughput_pct_ideal;
}

// numpy percentile, default linear method.
static double percentile_linear(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (static_cast<double>(v.size()) - 1.0) * q / 100.0;
    std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
    if (hi >= v.size()) hi = v.size() - 1;
    double frac = idx - static_cast<double>(lo);
    double a = v[lo], b = v[hi];
    // numpy's _lerp: diff-based form for stability
    double d = b - a;
    return frac < 0.5 ? a + d * frac : b - d * (1.0 - frac);
}

static double mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

static double py_round(double x, int nd) {
    // round-half-even like Python round()
    double m = std::pow(10.0, nd);
    double y = x * m;
    double r = std::nearbyint(y);  // default rounding mode: FE_TONEAREST (half even)
    // guard against x*m landing just off a .5 boundary
    return r / m;
}

// numpy.arange(0, stop, step) length
static std::size_t arange_len(double stop, double step) {
    double n = std::ceil(stop / step);
    std::size_t len = static_cast<std::size_t>(n);
    // adjust for floating point as numpy does
    if (len > 0 && (static_cast<double>(len - 1) * step) >= stop) --len;
    else if (static_cast<double>(len) * step < stop) ++len;
    return len;
}

struct DroopOut { long events; double max_slew; };

static DroopOut droop_events(const std::vector<double>& power, const double* u, std::size_t usize,
                             std::vector<double>& /*slew_all*/) {
    std::size_t n = power.size() > 0 ? power.size() - 1 : 0;
    long events = 0;
    double max_slew = 0.0;
    std::vector<double> slew(n);
    for (std::size_t i = 0; i < n; ++i) {
        slew[i] = std::fabs(power[i + 1] - power[i]) / DT_MS;
        if (slew[i] > max_slew) max_slew = slew[i];
    }
    std::size_t i = 0, k = 0;
    while (i < n) {
        if (slew[i] > SLEW_THRESHOLD_KW_PER_MS) {
            std::size_t j = i;
            double peak = 0.0;
            while (j < n && slew[j] > SLEW_THRESHOLD_KW_PER_MS) { peak = std::max(peak, slew[j]); ++j; }
            double p = DROOP_MAX_PROB * std::min(1.0, (peak - SLEW_THRESHOLD_KW_PER_MS) / SLEW_THRESHOLD_KW_PER_MS);
            if (u[k % usize] < p) ++events;
            ++k;
            i = j;
        } else {
            ++i;
        }
    }
    return {events, max_slew};
}

SimResult simulate(System sys, const Faults& f) {
    const bool tam0 = sys == System::Tam0;
    // node compute times
    std::vector<double> comp(std::size_t(N_STEPS) * N_NODES);
    for (std::size_t i = 0; i < comp.size(); ++i) comp[i] = T_COMPUTE_MS * f.jitter[i];
    for (int j = 0; j < f.n_prone; ++j) {
        std::size_t n = static_cast<std::size_t>(f.prone[static_cast<std::size_t>(j)]);
        for (int s = 0; s < N_STEPS; ++s) {
            std::size_t idx = std::size_t(s) * N_NODES + n;
            if (f.active[std::size_t(s) * f.n_prone + j]) comp[idx] = comp[idx] * f.slow[std::size_t(s) * f.n_prone + j];
        }
    }

    std::vector<double> step_lat(N_STEPS, 0.0);
    std::vector<double> iso_strag, iso_link, power_all, slew_all;
    long droop_total = 0, fp_count = 0, straggler_events = 0, flap_events = 0;
    for (int s = 0; s < N_STEPS; ++s)
        for (int l = 0; l < N_LINKS; ++l) flap_events += f.flaps[std::size_t(s) * N_LINKS + l];
    const double pacing_spread = tam0 ? MasterClockSmoother::pacing_spread_ms() : 0.0;
    const double deadline = STRAGGLER_DEADLINE_FACTOR * T_COMPUTE_MS;

    VetoP0Isolator veto;
    HotFlushRerouter flush;
    MasterClockSmoother rc;
    std::vector<double> load;
    std::array<bool, N_NODES> prone_mask{};
    for (int j = 0; j < f.n_prone; ++j) prone_mask[static_cast<std::size_t>(f.prone[static_cast<std::size_t>(j)])] = true;

    for (int s = 0; s < N_STEPS; ++s) {
        const double* ct = &comp[std::size_t(s) * N_NODES];
        const std::uint8_t* fps_row = &f.fp[std::size_t(s) * N_NODES];
        double t_comp_phase = 0.0;
        if (tam0) {
            int nv = 0, nfp = 0;
            t_comp_phase = veto.process_step(ct, fps_row, nv, nfp);
            straggler_events += nv;
            fp_count += nfp;
            for (int k = 0; k < nv; ++k) iso_strag.push_back(VetoP0Isolator::straggler_isolation_us());
        } else {
            std::array<bool, N_NODES> slow_mask{};
            for (int n = 0; n < N_NODES; ++n)
                if (prone_mask[static_cast<std::size_t>(n)] && ct[n] > deadline) slow_mask[static_cast<std::size_t>(n)] = true;
            double mx = 0.0;
            for (int n = 0; n < N_NODES; ++n) mx = std::max(mx, ct[n]);
            t_comp_phase = mx;
            for (int n = 0; n < N_NODES; ++n)
                if (slow_mask[static_cast<std::size_t>(n)]) { ++straggler_events; iso_strag.push_back((t_comp_phase - T_COMPUTE_MS) * 1000.0); }
        }

        const std::uint8_t* fl = &f.flaps[std::size_t(s) * N_LINKS];
        double max_link = 0.0;
        if (tam0) {
            int nf = 0;
            max_link = flush.process_step(fl, nf);
            for (int k = 0; k < nf; ++k) iso_link.push_back(HotFlushRerouter::link_isolation_us());
        } else {
            for (int l = 0; l < N_LINKS; ++l) {
                if (!fl[l]) continue;
                std::size_t idx = std::size_t(s) * N_LINKS + l;
                double v = f.flap_timeout[idx] + BASE_RECOVERY_MS + f.recovery_jit[idx];
                max_link = std::max(max_link, v);
                iso_link.push_back(v * 1000.0);
            }
        }
        double t_comm_phase = T_COMM_MS + max_link;

        double comp_len = t_comp_phase + pacing_spread;
        double total = comp_len + t_comm_phase + (tam0 ? PACING_CONTROL_OVERHEAD_MS : 0.0);
        std::size_t glen = arange_len(total + DT_MS, DT_MS);
        load.resize(glen);
        if (tam0) {
            rc.reset(0.0);
            bool first = true;
            for (std::size_t g = 0; g < glen; ++g) {
                double t = static_cast<double>(g) * DT_MS;
                double raw = MasterClockSmoother::staggered_load_frac(t, t_comp_phase) * MAXP_KW;
                if (first) { rc.reset(raw); first = false; }  // y = power[0]
                load[g] = rc.tick(raw);
            }
        } else {
            for (std::size_t g = 0; g < glen; ++g) {
                double t = static_cast<double>(g) * DT_MS;
                load[g] = (t < t_comp_phase ? P_COMPUTE_FRAC : P_COMM_FRAC) * MAXP_KW;
            }
        }
        DroopOut d = droop_events(load, &f.droop_u[(std::size_t(s) * 2 + 0) * 64], 64, slew_all);
        droop_total += d.events;
        power_all.insert(power_all.end(), load.begin(), load.end());
        step_lat[static_cast<std::size_t>(s)] = total + d.events * DROOP_PENALTY_MS;
    }

    double pmax = *std::max_element(power_all.begin(), power_all.end());
    double pmin = *std::min_element(power_all.begin(), power_all.end());
    // Global slew over the concatenated power trace (includes step-boundary jumps), as in Python.
    slew_all.resize(power_all.size() > 0 ? power_all.size() - 1 : 0);
    for (std::size_t i = 0; i < slew_all.size(); ++i) slew_all[i] = std::fabs(power_all[i + 1] - power_all[i]) / DT_MS;
    double ripple = pmax - pmin;
    double total_time = 0.0;
    for (double x : step_lat) total_time += x;
    std::vector<double> strag = iso_strag.empty() ? std::vector<double>{0.0} : iso_strag;
    std::vector<double> links = iso_link.empty() ? std::vector<double>{0.0} : iso_link;
    std::vector<double> iso = strag;
    iso.insert(iso.end(), links.begin(), links.end());

    SimResult r;
    r.power_ripple_peak_to_peak_kw = py_round(ripple, 4);
    r.power_ripple_peak_to_peak_pct_maxp = py_round(100.0 * ripple / MAXP_KW, 4);
    r.max_slew_kw_per_ms = py_round(*std::max_element(slew_all.begin(), slew_all.end()), 4);
    r.p99_slew_kw_per_ms = py_round(percentile_linear(slew_all, 99), 4);
    r.droop_induced_slowdown_events = droop_total;
    r.fault_isolation_time_mean_us = py_round(mean(iso), 3);
    r.fault_isolation_time_p99_us = py_round(percentile_linear(iso, 99), 3);
    r.straggler_isolation_time_mean_us = py_round(mean(strag), 3);
    r.flappy_link_isolation_time_mean_us = py_round(mean(links), 3);
    r.step_latency_p50_ms = py_round(percentile_linear(step_lat, 50), 4);
    r.step_latency_p99_ms = py_round(percentile_linear(step_lat, 99), 4);
    r.step_latency_mean_ms = py_round(mean(step_lat), 4);
    r.total_time_ms = py_round(total_time, 4);
    r.straggler_events = straggler_events;
    r.flappy_link_events = flap_events;
    double useful = tam0 ? 1.0 - STRAGGLER_FRAC : 1.0;
    r.capacity_factor_standins = tam0 ? py_round(useful, 6) : 1.0;
    r.false_positive_isolations = tam0 ? fp_count : 0;
    r.effective_throughput_pct_ideal = py_round(100.0 * useful * N_STEPS * IDEAL_STEP_MS / total_time, 4);
    r.effective_throughput_pct_ideal_ignoring_standins = py_round(100.0 * N_STEPS * IDEAL_STEP_MS / total_time, 4);
    return r;
}

}  // namespace tam0
