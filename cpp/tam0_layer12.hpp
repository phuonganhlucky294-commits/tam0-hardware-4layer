#pragma once
// Tam 0 Layer 1-2 core, C++17 port of layer12_hardware_faults.py
// CONTROLLED SYNTHETIC SIMULATION ON CPU (not real 220k GB300 hardware).
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace tam0 {

constexpr int SEED = 42;
constexpr int N_NODES = 256;
constexpr int N_STEPS = 200;
constexpr double MAXP_KW = 136.0;
constexpr double P_COMPUTE_FRAC = 0.90;
constexpr double P_COMM_FRAC = 0.50;
constexpr double T_COMPUTE_MS = 80.0;
constexpr double T_COMM_MS = 20.0;
constexpr double IDEAL_STEP_MS = T_COMPUTE_MS + T_COMM_MS;

constexpr double FLAP_P = 0.004;
constexpr int N_LINKS = 256;
constexpr double STRAGGLER_FRAC = 0.02;
constexpr double STRAGGLER_ACTIVE_P = 0.5;

constexpr double BASE_FLAP_TIMEOUT_MS = 8.0;
constexpr double BASE_RECOVERY_MS = 2.0;

constexpr double DT_MS = 0.05;
constexpr double SLEW_THRESHOLD_KW_PER_MS = 15.0;
constexpr double DROOP_MAX_PROB = 0.35;
constexpr double DROOP_PENALTY_MS = 6.0;

constexpr int N_GROUPS = 8;
constexpr double GROUP_OFFSET_MS = 2.0;
constexpr double RC_TAU_MS = 4.0;
constexpr double UPS_LOSS_FRAC = 0.015;
constexpr double PACING_CONTROL_OVERHEAD_MS = 0.2;

constexpr double VETO_DETECT_US = 0.8;
constexpr double HOTFLUSH_REROUTE_MS = 0.5;
constexpr double STRAGGLER_DEADLINE_FACTOR = 1.25;
constexpr double ISOLATION_SWITCH_MS = 0.3;
constexpr double FALSE_POSITIVE_P = 0.002;
constexpr double FALSE_POSITIVE_COST_MS = 0.4;

// Fault realisation exported from NumPy (seed=42) by export_faults.py.
struct Faults {
    int n_prone = 0;
    std::vector<std::int64_t> prone;
    std::vector<double> jitter;        // [S*N]
    std::vector<std::uint8_t> active;  // [S*n_prone]
    std::vector<double> slow;          // [S*n_prone]
    std::vector<std::uint8_t> flaps;   // [S*L]
    std::vector<double> flap_timeout;  // [S*L]
    std::vector<double> recovery_jit;  // [S*L]
    std::vector<double> droop_u;       // [S*2*64]
    std::vector<std::uint8_t> fp;      // [S*N]
    bool load(const std::string& path);
};

// ---------------- Layer 1: Master Clock ----------------
// 8-group phase-staggered pacing + first-order RC/UPS slew limiter (tau = 4 ms).
class MasterClockSmoother {
public:
    explicit MasterClockSmoother(double tau_ms = RC_TAU_MS, double dt_ms = DT_MS)
        : alpha_(dt_ms / (tau_ms + dt_ms)), y_(0.0) {}

    // Group offset for node n (staggered pacing).
    static double group_offset_ms(int node) { return (node % N_GROUPS) * GROUP_OFFSET_MS; }
    static double pacing_spread_ms() { return (N_GROUPS - 1) * GROUP_OFFSET_MS; }

    void reset(double y0) { y_ = y0; }
    // One RC/UPS tick: y += a * (x - y). O(1), no allocation.
    double tick(double x_kw) { y_ += alpha_ * (x_kw - y_); return y_; }
    double state() const { return y_; }

    // Raw (pre-filter) cluster load fraction at time t for a step whose compute
    // phase lasts comp_phase_ms for every node (staggered by group offset).
    static double staggered_load_frac(double t, double comp_phase_ms) {
        double acc = 0.0;
        for (int n = 0; n < N_NODES; ++n) {
            double t0 = group_offset_ms(n);
            bool in_comp = (t >= t0) && (t < t0 + comp_phase_ms);
            acc += in_comp ? P_COMPUTE_FRAC : P_COMM_FRAC;
        }
        return acc / N_NODES;
    }

private:
    double alpha_;
    double y_;
};

// ---------------- Layer 2: Veto P0 + Hot-Flush ----------------
// Fixed-array, O(1)-per-node straggler veto. No heap allocation.
class VetoP0Isolator {
public:
    VetoP0Isolator() : deadline_ms_(STRAGGLER_DEADLINE_FACTOR * T_COMPUTE_MS) { vetoed_.fill(0); }

    double deadline_ms() const { return deadline_ms_; }
    // Effective completion time of an isolated node: deadline + detect + switch
    // (stand-in replica has run the same work in parallel from step start).
    static double switch_time_ms() { return STRAGGLER_DEADLINE_FACTOR * T_COMPUTE_MS + VETO_DETECT_US / 1000.0 + ISOLATION_SWITCH_MS; }
    static double straggler_isolation_us() { return (STRAGGLER_DEADLINE_FACTOR * T_COMPUTE_MS - T_COMPUTE_MS) * 1000.0 + VETO_DETECT_US + ISOLATION_SWITCH_MS * 1000.0; }

    // Veto decision for one node. Returns effective compute time.
    double veto_node(int node, double compute_ms) {
        bool v = compute_ms > deadline_ms_;
        vetoed_[static_cast<std::size_t>(node)] = v ? 1 : 0;
        return v ? switch_time_ms() : compute_ms;
    }
    bool vetoed(int node) const { return vetoed_[static_cast<std::size_t>(node)] != 0; }

    // Scan all nodes of a step. Returns compute-phase duration incl. false-positive cost.
    double process_step(const double* ct, const std::uint8_t* fp, int& n_veto, int& n_fp) {
        n_veto = 0; n_fp = 0;
        double mx = 0.0;
        for (int n = 0; n < N_NODES; ++n) {
            double e = veto_node(n, ct[n]);
            if (vetoed_[static_cast<std::size_t>(n)]) ++n_veto;
            else if (fp[n]) ++n_fp;
            if (e > mx) mx = e;
        }
        return mx + n_fp * FALSE_POSITIVE_COST_MS;
    }

private:
    double deadline_ms_;
    std::array<std::uint8_t, N_NODES> vetoed_;
};

// Flappy-link hot-flush reroute: fixed array of alternate-path flags.
class HotFlushRerouter {
public:
    HotFlushRerouter() { rerouted_.fill(0); }
    static double link_isolation_us() { return VETO_DETECT_US + HOTFLUSH_REROUTE_MS * 1000.0; }
    // Returns added link latency (ms) for this link.
    double hot_flush(int link, bool flapped) {
        rerouted_[static_cast<std::size_t>(link)] = flapped ? 1 : 0;
        return flapped ? (VETO_DETECT_US / 1000.0 + HOTFLUSH_REROUTE_MS) : 0.0;
    }
    bool rerouted(int link) const { return rerouted_[static_cast<std::size_t>(link)] != 0; }
    // Max added latency across links (links recover in parallel).
    double process_step(const std::uint8_t* flaps, int& n_flaps) {
        n_flaps = 0;
        double mx = 0.0;
        for (int l = 0; l < N_LINKS; ++l) {
            double d = hot_flush(l, flaps[l] != 0);
            if (flaps[l]) ++n_flaps;
            if (d > mx) mx = d;
        }
        return mx;
    }
private:
    std::array<std::uint8_t, N_LINKS> rerouted_;
};

// ---------------- Full simulation ----------------
struct SimResult {
    double power_ripple_peak_to_peak_kw = 0, power_ripple_peak_to_peak_pct_maxp = 0;
    double max_slew_kw_per_ms = 0, p99_slew_kw_per_ms = 0;
    long droop_induced_slowdown_events = 0;
    double fault_isolation_time_mean_us = 0, fault_isolation_time_p99_us = 0;
    double straggler_isolation_time_mean_us = 0, flappy_link_isolation_time_mean_us = 0;
    double step_latency_p50_ms = 0, step_latency_p99_ms = 0, step_latency_mean_ms = 0;
    double total_time_ms = 0;
    long straggler_events = 0, flappy_link_events = 0;
    double capacity_factor_standins = 1.0;
    long false_positive_isolations = 0;
    double effective_throughput_pct_ideal = 0, effective_throughput_pct_ideal_ignoring_standins = 0;
    bool operator==(const SimResult& o) const;
};

enum class System { Baseline, Tam0 };
SimResult simulate(System sys, const Faults& f);

}  // namespace tam0
