"""Unit tests for the Tam 0 4-layer benchmark."""
import json

import layer12_hardware_faults as l12
import layer3_dynamic_looping as l3
import layer4_distillation_gate as l4


def _sets(splits):
    return {k: {tuple(i) for i in v} for k, v in splits.items()}


def _check_disjoint(splits):
    s = _sets(splits)
    assert s["train"].isdisjoint(s["val"])
    assert s["train"].isdisjoint(s["test"])
    assert s["val"].isdisjoint(s["test"])
    assert all(len(v) > 0 for v in s.values())


def test_layer3_splits_disjoint():
    _check_disjoint(l3.run(42)["_splits_items"])


def test_layer4_splits_disjoint():
    _check_disjoint(l4.run(42)["_splits_items"])


TIMING_KEYS = {"gate_overhead_ms", "gate_total_ms"}  # wall-clock measurements, not seed-determined


def _strip(r):
    r = dict(r)
    r.pop("_splits_items", None)

    def drop(o):
        if isinstance(o, dict):
            return {k: drop(v) for k, v in o.items() if k not in TIMING_KEYS}
        if isinstance(o, list):
            return [drop(v) for v in o]
        return o
    return json.dumps(drop(r), sort_keys=True)


def test_reproducible_seed42():
    assert _strip(l12.run(42)) == _strip(l12.run(42))
    assert _strip(l3.run(42)) == _strip(l3.run(42))
    assert _strip(l4.run(42)) == _strip(l4.run(42))


def test_layer12_slew_reduction_and_zero_droops():
    r = l12.run(42)
    b, t = r["baseline"], r["tam0_layer12"]
    assert t["max_slew_kw_per_ms"] < b["max_slew_kw_per_ms"]
    assert t["droop_induced_slowdown_events"] == 0
    assert t["effective_throughput_pct_ideal"] > b["effective_throughput_pct_ideal"]
    assert "fault_anchor" in r


def test_layer3_dynamic_saves_compute_and_preserves_accuracy():
    s = l3.run(42)["systems"]
    dyn, fixed = s["dynamic_looping_k1to3"], s["fixed_looped_k2"]
    assert dyn["effective_compute_cost"] < fixed["effective_compute_cost"]
    assert dyn["overall_acc"] >= fixed["overall_acc"] - 0.02
    assert dyn["overall_acc"] >= 0.70


def test_layer4_gate_rejects_poison_and_improves_accuracy():
    s = l4.run(42)["systems"]
    g, naive = s["distillation_with_layer4_gate"], s["naive_distillation_poisoned_no_gate"]
    assert g["poisoned_batch_rejection_rate"] >= 0.9
    assert g["clean_test_acc"] > naive["clean_test_acc"]
    assert g["rollback_count"] > 0
