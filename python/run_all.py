#!/usr/bin/env python3
"""Run Layers 1-2, 3 and 4 of the Tam 0 benchmark and save results."""
from __future__ import annotations

import json
import os
import time

import layer12_hardware_faults as l12
import layer3_dynamic_looping as l3
import layer4_distillation_gate as l4

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "benchmark_results.json")
SUMMARY = os.path.join(HERE, "benchmark_summary.md")


def main():
    t0 = time.perf_counter()
    r12 = l12.run(42)
    t1 = time.perf_counter()
    r3 = l3.run(42)
    t2 = time.perf_counter()
    r4 = l4.run(42)
    t3 = time.perf_counter()
    r3.pop("_splits_items", None)
    r4.pop("_splits_items", None)
    out = {
        "seed": 42,
        "label": "controlled synthetic simulations on CPU (not real hardware / not large models)",
        "layer12_hardware_faults": r12,
        "layer3_dynamic_looping": r3,
        "layer4_distillation_gate": r4,
        "runtime_s": {"layer12": round(t1 - t0, 3), "layer3": round(t2 - t1, 3),
                      "layer4": round(t3 - t2, 3), "total": round(t3 - t0, 3)},
    }
    with open(RESULTS, "w") as f:
        json.dump(out, f, indent=2)

    b, t = r12["baseline"], r12["tam0_layer12"]
    s3 = r3["systems"]
    s4 = r4["systems"]
    lines = [
        "# Tam 0 — Benchmark 4 lớp (mô phỏng tổng hợp có kiểm soát trên CPU, seed=42)",
        "",
        "## Lớp 1–2: lỗi phần cứng (baseline vs Tam 0)",
        "",
        "| Chỉ số | Baseline | Tam 0 Lớp 1–2 |",
        "|---|---|---|",
        f"| max slew (kW/ms) | {b['max_slew_kw_per_ms']} | {t['max_slew_kw_per_ms']} |",
        f"| droop slowdowns | {b['droop_induced_slowdown_events']} | {t['droop_induced_slowdown_events']} |",
        f"| throughput (% ideal) | {b['effective_throughput_pct_ideal']} | {t['effective_throughput_pct_ideal']} |",
        "",
        "Mốc tham chiếu công khai (fault_anchor): " + json.dumps(r12.get("fault_anchor", {}), ensure_ascii=False),
        "",
        "## Lớp 3: Dynamic Looping",
        "",
        "| Hệ | easy_acc | hard_acc | overall_acc | mean_k | effective_compute_cost | kv_proxy |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, v in s3.items():
        lines.append(f"| {name} | {v['easy_acc']} | {v['hard_acc']} | {v['overall_acc']} | {v['mean_k']} | {v['effective_compute_cost']} | {v['kv_proxy']} |")
    lines += ["", r3.get("note", ""), "",
              "## Lớp 4: Distillation Verification Gate", "",
              f"Teacher (looped k=2) clean test acc: {r4['teacher_looped_k2_clean_test_acc']}; poisoned teacher batches: {r4['poison_fraction_of_teacher_batches']}",
              "",
              "| Hệ | clean_test_acc | poisoned_batch_rejection_rate | false_reject_rate | gate_overhead_ms | rollback_count |",
              "|---|---|---|---|---|---|"]
    for name, v in s4.items():
        lines.append(f"| {name} | {v['clean_test_acc']} | {v['poisoned_batch_rejection_rate']} | {v['false_reject_rate']} | {v['gate_overhead_ms']} | {v['rollback_count']} |")
    lines += ["", f"Runtime (s): {json.dumps(out['runtime_s'])}", ""]
    with open(SUMMARY, "w") as f:
        f.write("\n".join(lines))

    print("=== Tam 0 4-layer benchmark (seed=42, synthetic CPU simulation) ===")
    print(f"[L1-2] baseline: max_slew={b['max_slew_kw_per_ms']} kW/ms, droops={b['droop_induced_slowdown_events']}, throughput={b['effective_throughput_pct_ideal']}%")
    print(f"[L1-2] tam0    : max_slew={t['max_slew_kw_per_ms']} kW/ms, droops={t['droop_induced_slowdown_events']}, throughput={t['effective_throughput_pct_ideal']}%")
    print(f"[L1-2] fault_anchor present: {'fault_anchor' in r12}")
    for name, v in s3.items():
        print(f"[L3] {name}: easy_acc={v['easy_acc']} hard_acc={v['hard_acc']} overall_acc={v['overall_acc']} "
              f"mean_k={v['mean_k']} effective_compute_cost={v['effective_compute_cost']} kv_proxy={v['kv_proxy']}")
    print(f"[L4] teacher_looped_k2 clean_test_acc={r4['teacher_looped_k2_clean_test_acc']}")
    for name, v in s4.items():
        print(f"[L4] {name}: clean_test_acc={v['clean_test_acc']} poisoned_batch_rejection_rate={v['poisoned_batch_rejection_rate']} "
              f"false_reject_rate={v['false_reject_rate']} gate_overhead_ms={v['gate_overhead_ms']} rollback_count={v['rollback_count']}")
    print(f"runtime_s={json.dumps(out['runtime_s'])}")
    print(f"saved: {RESULTS}")
    print(f"saved: {SUMMARY}")


if __name__ == "__main__":
    main()
