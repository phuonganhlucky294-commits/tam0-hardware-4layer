#!/usr/bin/env bash
# One-command reproduction of the Tam 0 4-layer benchmark (Python reference + C++17 Layer 1-2 core).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/results"

echo "==> [1/3] Python reference: Layers 1-2, 3, 4 (seed=42)"
( cd "$ROOT/python" && python3 run_all.py )
cp "$ROOT/python/benchmark_results.json" "$ROOT/results/benchmark_results.json"

echo
echo "==> [2/3] pytest"
PYTEST_LOG="$(mktemp)"
set +e
( cd "$ROOT/python" && pytest -q ) 2>&1 | tee "$PYTEST_LOG"
PYTEST_RC=${PIPESTATUS[0]}
set -e

echo
echo "==> [3/3] C++17 Layer 1-2 reflex core"
( cd "$ROOT/cpp" && python3 export_faults.py && make -s && ./tam0_layer12_bench faults_seed42.bin "$ROOT/results/cpp_benchmark_results.json" >/dev/null )

PY_PASS="$(grep -oE '[0-9]+ passed' "$PYTEST_LOG" | head -1 || true)"
rm -f "$PYTEST_LOG"
CPP_PASSED="$(python3 -c "import json;d=json.load(open('$ROOT/results/cpp_benchmark_results.json'));print(d['self_tests']['passed'],d['self_tests']['total'])")"
CPP_PASSED_N="${CPP_PASSED% *}"; CPP_TOTAL_N="${CPP_PASSED#* }"

echo
echo "==================== REPRODUCTION SUMMARY ===================="
python3 - "$ROOT/results/benchmark_results.json" "$ROOT/results/cpp_benchmark_results.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1])); c = json.load(open(sys.argv[2]))
b, t = p["layer12_hardware_faults"]["baseline"], p["layer12_hardware_faults"]["tam0_layer12"]
print(f"L1-2  max slew kW/ms : baseline {b['max_slew_kw_per_ms']} -> tam0 {t['max_slew_kw_per_ms']}")
print(f"L1-2  droop slowdowns: baseline {b['droop_induced_slowdown_events']} -> tam0 {t['droop_induced_slowdown_events']}")
print(f"L1-2  throughput %   : baseline {b['effective_throughput_pct_ideal']} -> tam0 {t['effective_throughput_pct_ideal']}")
s3 = p["layer3_dynamic_looping"]["systems"]
for k, v in s3.items():
    print(f"L3    {k:<24} acc={v['overall_acc']} cost={v['effective_compute_cost']}")
s4 = p["layer4_distillation_gate"]["systems"]
for k, v in s4.items():
    print(f"L4    {k:<40} acc={v['clean_test_acc']} poison_reject={v['poisoned_batch_rejection_rate']}")
h = c["hot_path_latency"]
d, s = h["decision_scope_1node_veto_1link_hotflush_1tick"], h["step_scope_veto256_hotflush256_masterclock_tick"]
print(f"C++   1-decision latency : P50 {d['p50_ns']:.0f} ns, P99 {d['p99_ns']:.0f} ns")
print(f"C++   256-node step scan : P50 {s['p50_us']:.3f} us, P99 {s['p99_us']:.3f} us")
cb, ct = c["baseline"], c["tam0_layer12"]
parity = (cb["max_slew_kw_per_ms"] == b["max_slew_kw_per_ms"] and ct["max_slew_kw_per_ms"] == t["max_slew_kw_per_ms"]
          and ct["effective_throughput_pct_ideal"] == t["effective_throughput_pct_ideal"])
print(f"C++   parity with Python L1-2 metrics: {'MATCH' if parity else 'MISMATCH'}")
PY
echo "pytest : ${PY_PASS:-none passed} (exit ${PYTEST_RC})"
echo "C++    : self-tests ${CPP_PASSED_N}/${CPP_TOTAL_N} passed"
echo "results: results/benchmark_results.json, results/cpp_benchmark_results.json"
if [ "${PYTEST_RC}" -eq 0 ] && [ "${CPP_PASSED_N}" = "${CPP_TOTAL_N}" ]; then
  echo "STATUS : PASS"
  echo "=============================================================="
  exit 0
else
  echo "STATUS : FAIL"
  echo "=============================================================="
  exit 1
fi
