#!/usr/bin/env python3
"""Layer 1-2 stress test: Unprotected Baseline vs Tam 0 Layer 1-2.

CONTROLLED SYNTHETIC SIMULATION ON CPU. This is NOT a measurement on real
220k GB300 hardware. All fault rates, time constants and overheads below are
explicit modelling assumptions, chosen to be plausible, not calibrated to
SpaceX/xAI logs (which are not public).

Cluster model: 256 nodes, bulk-synchronous training, 200 steps.
Each step = compute phase (nominal 80 ms, ~90% MaxP) + communication phase
(nominal 20 ms, ~50% MaxP). Power is normalised to a 136 kW/rack MaxP scale.

Faults (identical realisation shared by both systems, common random numbers):
  * square-wave power transients between compute and comm phases
  * flappy links: each link flaps down with prob FLAP_P per step; a down link
    must be recovered (baseline: timeout; Tam 0: Veto P0 + Hot-Flush reroute)
  * stragglers: 2% of nodes are straggler-prone; each straggler-prone node is
    slow (3x-5x) on a step with prob STRAGGLER_ACTIVE_P
"""
from __future__ import annotations

import numpy as np

SEED = 42
N_NODES = 256
N_STEPS = 200
MAXP_KW = 136.0
P_COMPUTE_FRAC = 0.90
P_COMM_FRAC = 0.50
T_COMPUTE_MS = 80.0
T_COMM_MS = 20.0
IDEAL_STEP_MS = T_COMPUTE_MS + T_COMM_MS

# --- fault assumptions ---
FLAP_P = 0.004                 # per link per step
N_LINKS = 256
STRAGGLER_FRAC = 0.02
STRAGGLER_ACTIVE_P = 0.5       # a straggler-prone node is slow on ~half the steps
STRAGGLER_SLOWDOWN = (3.0, 5.0)
NODE_JITTER_SIGMA = 0.02       # healthy-node compute-time jitter (relative)

# --- baseline fault handling ---
BASE_FLAP_TIMEOUT_MS = 8.0     # link timeout before recovery
BASE_RECOVERY_MS = 2.0
BASE_RECOVERY_JITTER_MS = 1.0

# --- droop / throttling model ---
DT_MS = 0.05                   # power trace resolution
SLEW_THRESHOLD_KW_PER_MS = 15.0
DROOP_MAX_PROB = 0.35
DROOP_PENALTY_MS = 6.0         # clock-throttle penalty per droop event

# --- Tam 0 Layer 1 assumptions ---
N_GROUPS = 8                   # staggered phase pacing groups (Master Clock)
GROUP_OFFSET_MS = 2.0          # offset between adjacent groups
RC_TAU_MS = 4.0                # UPS / RC buffer time constant
UPS_LOSS_FRAC = 0.015          # UPS conversion loss (energy overhead)
PACING_CONTROL_OVERHEAD_MS = 0.2

# --- Tam 0 Layer 2 assumptions ---
VETO_DETECT_US = 0.8           # modelled Veto P0 detection latency (<1 us target)
HOTFLUSH_REROUTE_MS = 0.5      # reroute to alternate path
STRAGGLER_DEADLINE_FACTOR = 1.25
ISOLATION_SWITCH_MS = 0.3
FALSE_POSITIVE_P = 0.002       # per healthy node per step flagged as straggler
FALSE_POSITIVE_COST_MS = 0.4   # re-check / re-admit cost


def generate_faults(seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n_prone = int(round(STRAGGLER_FRAC * N_NODES))
    prone = np.sort(rng.choice(N_NODES, size=n_prone, replace=False))
    jitter = rng.normal(1.0, NODE_JITTER_SIGMA, size=(N_STEPS, N_NODES))
    active = rng.random((N_STEPS, n_prone)) < STRAGGLER_ACTIVE_P
    slow = rng.uniform(*STRAGGLER_SLOWDOWN, size=(N_STEPS, n_prone))
    flaps = rng.random((N_STEPS, N_LINKS)) < FLAP_P
    flap_timeout = BASE_FLAP_TIMEOUT_MS + rng.uniform(0, 4.0, size=(N_STEPS, N_LINKS))
    recovery_jit = rng.uniform(0, BASE_RECOVERY_JITTER_MS, size=(N_STEPS, N_LINKS))
    droop_u = rng.random((N_STEPS, 2, 64))  # uniforms for droop draws
    fp = rng.random((N_STEPS, N_NODES)) < FALSE_POSITIVE_P
    return dict(prone=prone, jitter=jitter, active=active, slow=slow, flaps=flaps,
                flap_timeout=flap_timeout, recovery_jit=recovery_jit, droop_u=droop_u, fp=fp)


def node_compute_times(f: dict) -> np.ndarray:
    t = T_COMPUTE_MS * f["jitter"].copy()
    for j, n in enumerate(f["prone"]):
        t[:, n] = np.where(f["active"][:, j], t[:, n] * f["slow"][:, j], t[:, n])
    return t


def _droop_events(power: np.ndarray, u: np.ndarray) -> tuple[int, float]:
    """Count droop events: each contiguous excursion of |dP/dt| above threshold
    is one transient edge; it triggers throttling with probability rising with
    the excess slew."""
    slew = np.abs(np.diff(power)) / DT_MS
    over = slew > SLEW_THRESHOLD_KW_PER_MS
    events = 0
    max_slew = float(slew.max()) if slew.size else 0.0
    i = 0
    n = over.size
    k = 0
    while i < n:
        if over[i]:
            j = i
            peak = 0.0
            while j < n and over[j]:
                peak = max(peak, slew[j])
                j += 1
            p = DROOP_MAX_PROB * min(1.0, (peak - SLEW_THRESHOLD_KW_PER_MS) / SLEW_THRESHOLD_KW_PER_MS)
            if u[k % u.size] < p:
                events += 1
            k += 1
            i = j
        else:
            i += 1
    return events, max_slew


def _rc_filter(power: np.ndarray, tau_ms: float) -> np.ndarray:
    a = DT_MS / (tau_ms + DT_MS)
    out = np.empty_like(power)
    y = power[0]
    for i in range(power.size):
        y += a * (power[i] - y)
        out[i] = y
    return out


def simulate(system: str, f: dict) -> dict:
    assert system in ("baseline", "tam0")
    tam0 = system == "tam0"
    comp = node_compute_times(f)
    step_lat = np.zeros(N_STEPS)
    iso_times_us = []
    droop_total = 0
    power_segments = []
    fp_count = 0
    iso_strag_tam0 = []
    iso_link = []
    iso_strag_base = []
    straggler_events = 0
    flap_events = int(f["flaps"].sum())
    pacing_spread = (N_GROUPS - 1) * GROUP_OFFSET_MS if tam0 else 0.0

    for s in range(N_STEPS):
        ct = comp[s]
        if tam0:
            deadline = STRAGGLER_DEADLINE_FACTOR * T_COMPUTE_MS
            slow_mask = ct > deadline
            straggler_events += int(slow_mask.sum())
            eff = ct.copy()
            # stand-in replicas run the same work in parallel from step start,
            # so after detection + switch the replica result is already done
            switch = deadline + VETO_DETECT_US / 1000.0 + ISOLATION_SWITCH_MS
            eff[slow_mask] = switch
            iso_strag_tam0.extend([(deadline - T_COMPUTE_MS) * 1000.0 + VETO_DETECT_US + ISOLATION_SWITCH_MS * 1000.0] * int(slow_mask.sum()))
            fps = int((f["fp"][s] & ~slow_mask).sum())
            fp_count += fps
            t_comp_phase = float(eff.max()) + fps * FALSE_POSITIVE_COST_MS
        else:
            slow_mask = np.zeros(N_NODES, dtype=bool)
            for n in f["prone"]:
                if ct[n] > STRAGGLER_DEADLINE_FACTOR * T_COMPUTE_MS:
                    slow_mask[n] = True
            straggler_events += int(slow_mask.sum())
            t_comp_phase = float(ct.max())  # bulk-synchronous wait for slowest
            for n in np.where(slow_mask)[0]:
                # never isolated: fault persists until the slow node finishes
                iso_strag_base.append((t_comp_phase - T_COMPUTE_MS) * 1000.0)

        fl = f["flaps"][s]
        if tam0:
            per_link = np.where(fl, VETO_DETECT_US / 1000.0 + HOTFLUSH_REROUTE_MS, 0.0)
            for _ in range(int(fl.sum())):
                iso_link.append(VETO_DETECT_US + HOTFLUSH_REROUTE_MS * 1000.0)
        else:
            per_link = np.where(fl, f["flap_timeout"][s] + BASE_RECOVERY_MS + f["recovery_jit"][s], 0.0)
            for v in per_link[fl]:
                iso_link.append(float(v) * 1000.0)
        t_comm_phase = T_COMM_MS + float(per_link.max())

        # power trace for this step (per-node phases)
        comp_len = t_comp_phase + pacing_spread
        total = comp_len + t_comm_phase + (PACING_CONTROL_OVERHEAD_MS if tam0 else 0.0)
        grid = np.arange(0.0, total + DT_MS, DT_MS)
        if tam0:
            offsets = (np.arange(N_NODES) % N_GROUPS) * GROUP_OFFSET_MS
            load = np.zeros_like(grid)
            per_node_compute = np.full(N_NODES, t_comp_phase)
            for n in range(N_NODES):
                t0 = offsets[n]
                in_comp = (grid >= t0) & (grid < t0 + per_node_compute[n])
                load += np.where(in_comp, P_COMPUTE_FRAC, P_COMM_FRAC)
            load /= N_NODES
            load = _rc_filter(load * MAXP_KW, RC_TAU_MS)
        else:
            in_comp = grid < t_comp_phase
            load = np.where(in_comp, P_COMPUTE_FRAC, P_COMM_FRAC) * MAXP_KW
        d1, ms1 = _droop_events(load, f["droop_u"][s, 0])
        droop_total += d1
        power_segments.append(load)

        step_lat[s] = total + d1 * DROOP_PENALTY_MS

    power = np.concatenate(power_segments)
    ripple_kw = float(power.max() - power.min())
    slew = np.abs(np.diff(power)) / DT_MS
    total_time = float(step_lat.sum())
    strag = np.array(iso_strag_tam0 if tam0 else iso_strag_base) if (iso_strag_tam0 or iso_strag_base) else np.array([0.0])
    links = np.array(iso_link) if iso_link else np.array([0.0])
    iso = np.concatenate([strag, links])
    res = {
        "power_ripple_peak_to_peak_kw": round(ripple_kw, 4),
        "power_ripple_peak_to_peak_pct_maxp": round(100.0 * ripple_kw / MAXP_KW, 4),
        "max_slew_kw_per_ms": round(float(slew.max()), 4),
        "p99_slew_kw_per_ms": round(float(np.percentile(slew, 99)), 4),
        "droop_induced_slowdown_events": int(droop_total),
        "fault_isolation_time_mean_us": round(float(iso.mean()), 3),
        "fault_isolation_time_p99_us": round(float(np.percentile(iso, 99)), 3),
        "straggler_isolation_time_mean_us": round(float(strag.mean()), 3),
        "flappy_link_isolation_time_mean_us": round(float(links.mean()), 3),
        "step_latency_p50_ms": round(float(np.percentile(step_lat, 50)), 4),
        "step_latency_p99_ms": round(float(np.percentile(step_lat, 99)), 4),
        "step_latency_mean_ms": round(float(step_lat.mean()), 4),
        "total_time_ms": round(total_time, 4),
        "straggler_events": int(straggler_events),
        "flappy_link_events": flap_events,
    }
    if tam0:
        useful = 1.0 - STRAGGLER_FRAC  # 2% nodes held as stand-ins / redundancy
        res["capacity_factor_standins"] = round(useful, 6)
        res["false_positive_isolations"] = int(fp_count)
        res["ups_conversion_loss_frac"] = UPS_LOSS_FRAC
        res["pacing_spread_ms_per_step"] = pacing_spread
    else:
        useful = 1.0
        res["capacity_factor_standins"] = 1.0
        res["false_positive_isolations"] = 0
    res["effective_throughput_pct_ideal"] = round(100.0 * useful * N_STEPS * IDEAL_STEP_MS / total_time, 4)
    res["effective_throughput_pct_ideal_ignoring_standins"] = round(100.0 * N_STEPS * IDEAL_STEP_MS / total_time, 4)
    return res


def run(seed: int = SEED) -> dict:
    f = generate_faults(seed)
    base = simulate("baseline", f)
    tam0 = simulate("tam0", f)
    return {
        "label": "controlled synthetic simulation on CPU (not real 220k GB300 hardware)",
        "seed": seed,
        "config": {
            "nodes": N_NODES, "steps": N_STEPS, "maxp_kw_per_rack": MAXP_KW,
            "compute_phase_frac_maxp": P_COMPUTE_FRAC, "comm_phase_frac_maxp": P_COMM_FRAC,
            "flap_prob_per_link_step": FLAP_P, "straggler_frac": STRAGGLER_FRAC,
            "straggler_active_prob": STRAGGLER_ACTIVE_P, "straggler_slowdown": list(STRAGGLER_SLOWDOWN),
            "tam0_groups": N_GROUPS, "tam0_group_offset_ms": GROUP_OFFSET_MS, "rc_tau_ms": RC_TAU_MS,
        },
        "fault_anchor": {
            "note": "public reference anchors for context only; the simulation above is synthetic and not calibrated to these logs",
            "meta_llama3_405b": {
                "cluster_gpus": 16384, "run_days": 54, "unexpected_interruptions": 419,
                "gpu_hbm_fault_share_pct": 58.7, "network_link_fault_share_pct": 4.1,
                "source": "Meta, The Llama 3 Herd of Models (2024), training reliability section",
            },
            "spacex_gb300": {
                "cluster_gpus": 220000,
                "power_transients": "50% -> 90% MaxP phase transitions (compute vs communication)",
                "links": "flappy links",
            },
        },
        "baseline": base,
        "tam0_layer12": tam0,
        "honest_overheads_tam0": {
            "pacing_spread_ms_per_step": (N_GROUPS - 1) * GROUP_OFFSET_MS,
            "pacing_control_overhead_ms_per_step": PACING_CONTROL_OVERHEAD_MS,
            "standin_capacity_reserved_frac": STRAGGLER_FRAC,
            "ups_conversion_loss_frac": UPS_LOSS_FRAC,
            "false_positive_isolations": tam0["false_positive_isolations"],
            "hotflush_reroute_ms_per_flap": HOTFLUSH_REROUTE_MS,
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2))
