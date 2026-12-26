// Benchmark driver for Tam 0 Layer 1-2 C++17 port.
#include "tam0_layer12.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace tam0;
using Clock = std::chrono::steady_clock;

static volatile double g_sink = 0.0;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static std::string res_json(const SimResult& r, bool tam0) {
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(4);
    o << "{\n";
    o << "      \"power_ripple_peak_to_peak_kw\": " << r.power_ripple_peak_to_peak_kw << ",\n";
    o << "      \"power_ripple_peak_to_peak_pct_maxp\": " << r.power_ripple_peak_to_peak_pct_maxp << ",\n";
    o << "      \"max_slew_kw_per_ms\": " << r.max_slew_kw_per_ms << ",\n";
    o << "      \"p99_slew_kw_per_ms\": " << r.p99_slew_kw_per_ms << ",\n";
    o << "      \"droop_induced_slowdown_events\": " << r.droop_induced_slowdown_events << ",\n";
    o.precision(3);
    o << "      \"fault_isolation_time_mean_us\": " << r.fault_isolation_time_mean_us << ",\n";
    o << "      \"fault_isolation_time_p99_us\": " << r.fault_isolation_time_p99_us << ",\n";
    o << "      \"straggler_isolation_time_mean_us\": " << r.straggler_isolation_time_mean_us << ",\n";
    o << "      \"flappy_link_isolation_time_mean_us\": " << r.flappy_link_isolation_time_mean_us << ",\n";
    o.precision(4);
    o << "      \"step_latency_p50_ms\": " << r.step_latency_p50_ms << ",\n";
    o << "      \"step_latency_p99_ms\": " << r.step_latency_p99_ms << ",\n";
    o << "      \"step_latency_mean_ms\": " << r.step_latency_mean_ms << ",\n";
    o << "      \"total_time_ms\": " << r.total_time_ms << ",\n";
    o << "      \"straggler_events\": " << r.straggler_events << ",\n";
    o << "      \"flappy_link_events\": " << r.flappy_link_events << ",\n";
    o.precision(6);
    o << "      \"capacity_factor_standins\": " << r.capacity_factor_standins << ",\n";
    o << "      \"false_positive_isolations\": " << r.false_positive_isolations;
    if (tam0) { o.precision(3); o << ",\n      \"ups_conversion_loss_frac\": " << UPS_LOSS_FRAC
                                  << ",\n      \"pacing_spread_ms_per_step\": " << MasterClockSmoother::pacing_spread_ms(); }
    o.precision(4);
    o << ",\n      \"effective_throughput_pct_ideal\": " << r.effective_throughput_pct_ideal << ",\n";
    o << "      \"effective_throughput_pct_ideal_ignoring_standins\": " << r.effective_throughput_pct_ideal_ignoring_standins << "\n";
    o << "    }";
    return o.str();
}

static double pct(std::vector<double>& v, double q) {
    std::sort(v.begin(), v.end());
    double idx = (v.size() - 1) * q / 100.0;
    std::size_t lo = (std::size_t)std::floor(idx), hi = (std::size_t)std::ceil(idx);
    double fr = idx - lo;
    return v[lo] + (v[hi] - v[lo]) * fr;
}

int main(int argc, char** argv) {
    std::string fault_path = argc > 1 ? argv[1] : "faults_seed42.bin";
    std::string out_path = argc > 2 ? argv[2] : "cpp_benchmark_results.json";
    double py_wall_ms = argc > 3 ? std::atof(argv[3]) : -1.0;

    Faults f;
    if (!f.load(fault_path)) { std::cerr << "cannot load " << fault_path << "\n"; return 2; }

    // ---- full simulation timing (best of 3, plus median) ----
    std::vector<double> tb, tt;
    SimResult base, t0;
    for (int rep = 0; rep < 3; ++rep) {
        auto a = Clock::now(); base = simulate(System::Baseline, f); tb.push_back(ms_since(a));
        auto b = Clock::now(); t0 = simulate(System::Tam0, f); tt.push_back(ms_since(b));
    }
    std::sort(tb.begin(), tb.end()); std::sort(tt.begin(), tt.end());
    double cpp_best_ms = tb[0] + tt[0];
    double cpp_median_ms = tb[1] + tt[1];

    // ---- determinism: second independent run ----
    SimResult base2 = simulate(System::Baseline, f);
    SimResult t02 = simulate(System::Tam0, f);

    // ---- hot-path microbenchmark ----
    constexpr int N_ITER = 100000;
    VetoP0Isolator veto;
    HotFlushRerouter flush;
    MasterClockSmoother rc(RC_TAU_MS, DT_MS);
    rc.reset(P_COMM_FRAC * MAXP_KW);
    // Pre-built inputs (outside timed region): node compute times and link states for 200 steps.
    std::vector<double> ct(std::size_t(N_STEPS) * N_NODES);
    for (std::size_t i = 0; i < ct.size(); ++i) ct[i] = T_COMPUTE_MS * f.jitter[i];
    for (int j = 0; j < f.n_prone; ++j) {
        std::size_t n = (std::size_t)f.prone[(std::size_t)j];
        for (int s = 0; s < N_STEPS; ++s) {
            std::size_t idx = (std::size_t)s * N_NODES + n;
            if (f.active[(std::size_t)s * f.n_prone + j]) ct[idx] *= f.slow[(std::size_t)s * f.n_prone + j];
        }
    }
    std::vector<double> lat_ns(N_ITER), lat_node_ns(N_ITER), lat_timer_ns(N_ITER);
    // warm-up
    for (int i = 0; i < 1000; ++i) {
        int s = i % N_STEPS, nv, nf, nfl;
        double a = veto.process_step(&ct[(std::size_t)s * N_NODES], &f.fp[(std::size_t)s * N_NODES], nv, nf);
        double b = flush.process_step(&f.flaps[(std::size_t)s * N_LINKS], nfl);
        double c = rc.tick(MasterClockSmoother::staggered_load_frac(i * DT_MS, a) * MAXP_KW);
        g_sink = a + b + c;
    }
    // timer overhead baseline (empty timed region)
    for (int i = 0; i < N_ITER; ++i) {
        auto a = Clock::now();
        auto b = Clock::now();
        lat_timer_ns[(std::size_t)i] = std::chrono::duration<double, std::nano>(b - a).count();
    }
    for (int i = 0; i < N_ITER; ++i) {
        int s = i % N_STEPS, nv, nf, nfl;
        const double* row = &ct[(std::size_t)s * N_NODES];
        const std::uint8_t* fpr = &f.fp[(std::size_t)s * N_NODES];
        const std::uint8_t* flr = &f.flaps[(std::size_t)s * N_LINKS];
        auto a = Clock::now();
        double x = veto.process_step(row, fpr, nv, nf);          // Veto P0 over 256 nodes
        double y = flush.process_step(flr, nfl);                  // Hot-Flush over 256 links
        double z = rc.tick(MasterClockSmoother::staggered_load_frac((i % 4000) * DT_MS, x) * MAXP_KW);  // Master Clock tick
        auto b = Clock::now();
        g_sink = x + y + z + nv + nf + nfl;
        lat_ns[(std::size_t)i] = std::chrono::duration<double, std::nano>(b - a).count();
    }
    // per-decision latency: one VetoP0 node decision + one HotFlush link decision + one MasterClock tick
    for (int i = 0; i < N_ITER; ++i) {
        int s = i % N_STEPS;
        int n = i % N_NODES;
        auto a = Clock::now();
        double x = veto.veto_node(n, ct[(std::size_t)s * N_NODES + n]);
        double y = flush.hot_flush(n, f.flaps[(std::size_t)s * N_LINKS + n] != 0);
        double z = rc.tick(100.0 + (i & 1));
        auto b = Clock::now();
        g_sink = x + y + z;
        lat_node_ns[(std::size_t)i] = std::chrono::duration<double, std::nano>(b - a).count();
    }

    struct Stats { double p50, p99, p999, mx, mean; };
    auto stats = [](std::vector<double> v) {
        Stats s; s.p50 = pct(v, 50); s.p99 = pct(v, 99); s.p999 = pct(v, 99.9);
        s.mx = *std::max_element(v.begin(), v.end());
        double sum = 0; for (double x : v) sum += x; s.mean = sum / v.size();
        return s;
    };
    Stats S = stats(lat_ns), SN = stats(lat_node_ns), ST = stats(lat_timer_ns);

    // ---- self-tests ----
    struct T { std::string name; bool pass; std::string detail; };
    std::vector<T> tests;
    auto add = [&](const std::string& n, bool p, const std::string& d) { tests.push_back({n, p, d}); };
    {
        std::ostringstream d; d << "tam0 droops=" << t0.droop_induced_slowdown_events << " baseline droops=" << base.droop_induced_slowdown_events;
        add("zero_droops_tam0", t0.droop_induced_slowdown_events == 0, d.str());
    }
    {
        double red = 100.0 * (1.0 - t0.max_slew_kw_per_ms / base.max_slew_kw_per_ms);
        std::ostringstream d; d.setf(std::ios::fixed); d.precision(2);
        d << "baseline=" << base.max_slew_kw_per_ms << " tam0=" << t0.max_slew_kw_per_ms << " reduction_pct=" << red;
        add("slew_reduction_ge_85pct", red >= 85.0, d.str());
    }
    {
        std::ostringstream d; d.setf(std::ios::fixed); d.precision(4);
        d << "baseline=" << base.effective_throughput_pct_ideal << " tam0=" << t0.effective_throughput_pct_ideal;
        add("throughput_improvement", t0.effective_throughput_pct_ideal > base.effective_throughput_pct_ideal, d.str());
    }
    add("deterministic_repeatability_2_runs", base == base2 && t0 == t02, "baseline and tam0 results identical across 2 runs");
    {
        // Veto P0 correctness: every node above deadline is vetoed and replaced by switch time;
        // every node at/below deadline passes through unchanged; counts match full sim.
        VetoP0Isolator v;
        bool ok = true; long veto_total = 0;
        double dl = v.deadline_ms();
        for (int s = 0; s < N_STEPS; ++s) {
            for (int n = 0; n < N_NODES; ++n) {
                double c = ct[(std::size_t)s * N_NODES + n];
                double e = v.veto_node(n, c);
                bool expect = c > dl;
                if (v.vetoed(n) != expect) ok = false;
                if (expect) { ++veto_total; if (e != VetoP0Isolator::switch_time_ms()) ok = false; }
                else if (e != c) ok = false;
            }
        }
        // boundary checks
        if (v.veto_node(0, dl) != dl || v.vetoed(0)) ok = false;
        if (v.veto_node(0, dl + 1e-9) != VetoP0Isolator::switch_time_ms() || !v.vetoed(0)) ok = false;
        if (veto_total != t0.straggler_events) ok = false;
        std::ostringstream d; d << "vetoed_nodes=" << veto_total << " sim_straggler_events=" << t0.straggler_events
                                << " deadline_ms=" << dl << " switch_ms=" << VetoP0Isolator::switch_time_ms();
        add("veto_p0_correctness", ok, d.str());
    }
    {
        // Hot-Flush correctness
        HotFlushRerouter h; bool ok = true;
        if (h.hot_flush(3, false) != 0.0 || h.rerouted(3)) ok = false;
        if (h.hot_flush(4, true) != VETO_DETECT_US / 1000.0 + HOTFLUSH_REROUTE_MS || !h.rerouted(4)) ok = false;
        add("hot_flush_correctness", ok, "flapped link rerouted with 0.5008 ms added; healthy link untouched");
    }
    {
        // Parity with Python reference (seed=42) metrics
        bool ok = base.max_slew_kw_per_ms == 1088.0 && base.droop_induced_slowdown_events == 67 &&
                  base.effective_throughput_pct_ideal == 26.525 && base.fault_isolation_time_mean_us == 202011.165 &&
                  base.straggler_events == 508 && base.flappy_link_events == 202 &&
                  t0.max_slew_kw_per_ms == 134.0342 && t0.droop_induced_slowdown_events == 0 &&
                  t0.effective_throughput_pct_ideal == 72.742 && t0.fault_isolation_time_mean_us == 14667.561 &&
                  t0.false_positive_isolations == 104 && t0.straggler_events == 508;
        add("parity_with_python_reference_seed42", ok, "compares key metrics to benchmark_results.json layer12");
    }
    int npass = 0; for (auto& t : tests) npass += t.pass ? 1 : 0;

    // ---- JSON ----
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o << "{\n  \"label\": \"C++17 port of Layer 1-2: controlled synthetic simulation on CPU (not real hardware)\",\n";
    o << "  \"seed\": 42,\n";
    o << "  \"fault_input\": \"faults_seed42.bin (exact NumPy PCG64 seed=42 realisation exported by export_faults.py)\",\n";
    o << "  \"baseline\": " << res_json(base, false) << ",\n";
    o << "  \"tam0_layer12\": " << res_json(t0, true) << ",\n";
    o.precision(3);
    o << "  \"wall_clock\": {\n";
    o << "    \"cpp_full_sim_baseline_plus_tam0_best_ms\": " << cpp_best_ms << ",\n";
    o << "    \"cpp_full_sim_baseline_plus_tam0_median_ms\": " << cpp_median_ms << ",\n";
    o << "    \"cpp_baseline_best_ms\": " << tb[0] << ",\n    \"cpp_tam0_best_ms\": " << tt[0] << ",\n";
    o << "    \"python_layer12_wall_ms\": " << py_wall_ms << ",\n";
    o << "    \"speedup_python_over_cpp_best\": " << (py_wall_ms > 0 ? py_wall_ms / cpp_best_ms : -1.0) << ",\n";
    o << "    \"note\": \"Python wall includes interpreter startup + NumPy import + RNG generation; C++ wall is simulation only (fault file loaded beforehand)\"\n  },\n";
    auto sj = [&](const char* name, const Stats& s, bool comma) {
        o << "    \"" << name << "\": {\"p50_ns\": " << s.p50 << ", \"p99_ns\": " << s.p99 << ", \"p999_ns\": " << s.p999
          << ", \"max_ns\": " << s.mx << ", \"mean_ns\": " << s.mean
          << ", \"p50_us\": " << s.p50 / 1000 << ", \"p99_us\": " << s.p99 / 1000 << ", \"p999_us\": " << s.p999 / 1000
          << ", \"max_us\": " << s.mx / 1000 << "}" << (comma ? "," : "") << "\n";
    };
    o << "  \"hot_path_latency\": {\n    \"iterations\": " << N_ITER << ",\n";
    o << "    \"clock\": \"std::chrono::steady_clock\",\n";
    sj("step_scope_veto256_hotflush256_masterclock_tick", S, true);
    sj("decision_scope_1node_veto_1link_hotflush_1tick", SN, true);
    sj("timer_overhead_empty_region", ST, false);
    o << "    ,\"step_scope_p99_under_1us\": " << (S.p99 < 1000.0 ? "true" : "false") << ",\n";
    o << "    \"decision_scope_p99_under_1us\": " << (SN.p99 < 1000.0 ? "true" : "false") << "\n  },\n";
    o << "  \"self_tests\": {\n    \"passed\": " << npass << ", \"total\": " << tests.size() << ",\n    \"cases\": [\n";
    for (std::size_t i = 0; i < tests.size(); ++i)
        o << "      {\"name\": \"" << tests[i].name << "\", \"pass\": " << (tests[i].pass ? "true" : "false") << ", \"detail\": \"" << tests[i].detail << "\"}" << (i + 1 < tests.size() ? "," : "") << "\n";
    o << "    ]\n  }\n}\n";

    std::cout << o.str();
    std::ofstream out(out_path);
    out << o.str();
    return npass == (int)tests.size() ? 0 : 1;
}
