# Tâm 0 — 4-Layer Hardware & Cognitive-Control Architecture Benchmark

**CPU reference implementation (Python/NumPy) + C++17 Layer 1–2 reflex core.**

This repository contains a reproducible, controlled **synthetic simulation** of a four-layer
"Tâm 0" architecture for AI-cluster hardware resilience and cognitive control:

| Layer | Component | Question tested |
|---|---|---|
| 1–2 | Master Clock (8 staggered pacing groups), UPS/RC power smoothing, Veto P0 isolation, Hot-Flush link reroute | Can active pacing + fast isolation reduce power-transient slew, voltage-droop slowdowns and fault stalls? |
| 3 | Dynamic looping (k ∈ {1,2,3}) with a margin-based early-exit router | Can adaptive reasoning depth keep accuracy while spending less compute than fixed looping? |
| 4 | Distillation Verification Gate (KL anomaly check vs. Golden-Seed label anchor + held-out val-loss guard + rollback) | Can a gate stop poisoned/drifted teacher batches from degrading a distilled student? |

All results use `seed=42`. Everything here is a model on a CPU; see **Honest Scope & Limitations**.

## Reproduce in one command

Requirements: Python ≥ 3.9 with NumPy, `pytest`, and `g++` with C++17 support (tested with g++ 14.2.0).

```bash
git clone <repository-url>
cd tam0-hardware-4layer-open
./reproduce.sh
```

`reproduce.sh` runs, in order:

1. `python3 run_all.py` in `python/` — Layers 1–2, 3, 4 → `results/benchmark_results.json`
2. `pytest -q` in `python/` — 6 tests (reproducibility with seed=42, disjoint train/val/test splits, layer-level assertions)
3. `python3 export_faults.py` + `make` + `./tam0_layer12_bench` in `cpp/` — exports the exact NumPy seed=42 fault realisation, builds the C++17 core (`-O3 -std=c++17 -march=native -Wall -Wextra`), runs 7 self-tests and a 100,000-iteration latency measurement → `results/cpp_benchmark_results.json`

It exits with code `0` only if pytest passes and all C++ self-tests pass, and prints a `STATUS : PASS` summary.

Manual steps:

```bash
cd python && python3 run_all.py && pytest -q && cd ..
cd cpp && python3 export_faults.py && make && ./tam0_layer12_bench && cd ..
```

## Verified results (seed = 42)

### Layers 1–2 — hardware faults (256-node bulk-synchronous cluster model, 200 steps)

| Metric | Baseline | Tâm 0 L1–2 |
|---|---|---|
| Max power slew (kW/ms) | 1088.0 | **134.0342** (−87.68%) |
| Droop-induced slowdown events | 67 | **0** |
| Effective throughput (% of ideal) | 26.525 | **72.742** |
| Mean fault isolation time (µs) | 202,011.165 | 14,667.561 |
| False-positive isolations | 0 | 104 |

### Layer 3 — dynamic looping (modular arithmetic mod 11, easy 1-hop / hard 2-hop)

| System | Easy acc | Hard acc | Overall acc | Mean k | Effective compute cost | KV proxy |
|---|---|---|---|---|---|---|
| Unlooped k=1 | 1.000000 | 0.969849 | 0.972603 | 1.0 | 1.00 | 1.0 |
| Fixed looped k=2 | 1.000000 | 0.984925 | 0.986301 | 2.0 | 2.00 | 2.0 |
| Dynamic looping k=1..3 | 1.000000 | 1.000000 | **1.000000** | 1.0 | **1.03** | 1.0 |

### Layer 4 — distillation verification gate (teacher looped k=2 clean test acc 0.990868; 20% of teacher batches poisoned by +3 mod 11 shift)

| System | Clean test acc | Poisoned-batch rejection | False-reject rate | Gate overhead (ms/batch) | Rollbacks |
|---|---|---|---|---|---|
| Direct student (hard labels) | 0.744292 | — | — | 0.0 | 0 |
| Naive distillation, poisoned, no gate | 0.543379 | 0.0 | 0.0 | 0.0 | 0 |
| Distillation + Layer 4 gate | **0.703196** | **1.0** | 0.0 | 0.340625 | 526 |

### C++17 Layer 1–2 reflex core — hot-path latency (100,000 iterations, `std::chrono::steady_clock`)

| Scope | P50 | P99 | P99.9 | Max | P99 < 1 µs? |
|---|---|---|---|---|---|
| 1 decision: 1-node Veto P0 + 1-link Hot-Flush + 1 Master Clock tick | 32 ns | **44 ns** | 50 ns | 277 ns | **Yes** |
| 1 step: sequential scan of 256 nodes + 256 links + 1 Master Clock tick | 908 ns (0.908 µs) | **1,204 ns (1.204 µs)** | 1.643 µs | 37.710 µs | No |
| Timer overhead (empty timed region) | 29 ns | 30 ns | 37 ns | — | — |

The C++ port reproduces the Python Layer 1–2 metrics exactly (7/7 self-tests pass, including parity with the Python reference at seed=42).
Design reading: to keep P99 reliably under 1 µs, the Veto P0 reflex should run distributed at each node (~44 ns per decision) rather than as one central sequential scan of all 256 nodes (~1.2 µs at P99).

## Honest Scope & Limitations

- **Synthetic CPU simulation, not physical hardware.** Layers 1–2 model a 256-node cluster with assumed fault rates, time constants and overheads chosen to be plausible; they are not calibrated to, or measured on, real GPU clusters, power delivery, PCIe or network fabrics. Public reference anchors in the results (e.g. Meta Llama 3 training-reliability figures) are context only.
- **Layer 3 early-exit caveat.** On this structured mod-11 task, one core pass already generalises to both 1-hop and 2-hop inputs, so the margin router exits early on most inputs. The compute saving (1.03 vs 2.00) is measured against fixed k=2 and may not transfer to harder tasks where deeper loops are actually needed.
- **Layer 4 Golden-Seed anchor caveat.** The gate's KL anomaly check compares teacher batches against a Golden-Seed anchor built from trusted clean labels, so it assumes access to trusted labels. Also, the gated student reaches 70.32% clean test accuracy, which recovers most of the loss from poisoning (54.34% without the gate) but remains below the directly trained student (74.43%).
- **UPS conversion loss.** The 1.5% UPS conversion loss is recorded as a parameter but is not subtracted from the throughput figures, in either the Python or the C++ version.
- **C++ vs Python wall-clock.** The C++ full simulation is faster than Python, but the Python wall time includes interpreter startup, the NumPy import and random-number generation, while the C++ wall time is simulation only (fault file loaded beforehand); the ratio is therefore not a pure language speed-up.
- **Latency numbers** are for compiled C++ on a Linux CPU and include the clock-read overhead (~29 ns). They exclude physical sensor, PCIe and network latency.
- **Layer 1–2 side effect.** Tâm 0 records 104 false-positive isolations versus 0 for the baseline.

## Repository layout

```
python/   layer12_hardware_faults.py, layer3_dynamic_looping.py, layer4_distillation_gate.py, run_all.py, test_benchmark.py
cpp/      tam0_layer12.hpp, tam0_layer12.cpp, bench_main.cpp, export_faults.py, Makefile
results/  benchmark_results.json, cpp_benchmark_results.json (verified outputs)
reproduce.sh, README.md, LICENSE (MIT)
```

## License

MIT — see [LICENSE](LICENSE).

---

## Tóm tắt tiếng Việt

**Kho mã này là gì:** Benchmark 4 lớp của kiến trúc phần cứng và điều khiển nhận thức **Tâm 0**, gồm bản tham chiếu Python/NumPy chạy trên CPU và lõi phản xạ C++17 cho Lớp 1–2.

- **Lớp 1–2:** Tâm 0 giảm sốc công suất tối đa từ 1088.0 xuống 134.0342 kW/ms (−87.68%), đưa số lần sụt áp gây chậm từ 67 về **0**, và nâng thông lượng từ 26.525% lên **72.742%**.
- **Lớp 3:** Lặp động đạt độ chính xác 100% với chi phí tính toán 1.03, so với 2.00 của lặp cố định k=2.
- **Lớp 4:** Cổng kiểm định chặn 100% lô thầy bị đầu độc, kéo độ chính xác từ 54.34% lên 70.32%.
- **C++17 (100,000 nhịp):** Một quyết định đơn có P50 32 ns, P99 **44 ns** (< 1 µs); quét tuần tự cả 256 nút có P50 0.908 µs, P99 **1.204 µs** (hơi vượt 1 µs).

**Chạy lại bằng một lệnh:** `./reproduce.sh` — chạy Python, `pytest` (6 bài) và bản C++ (7/7 tự kiểm tra).

**Giới hạn trung thực:** Đây là mô phỏng tổng hợp trên CPU, chưa phải phần cứng GPU hay mạng liên kết thật. Ở Lớp 3, bài toán mod 11 khá dễ nên bộ định tuyến thường thoát sớm ngay vòng đầu. Ở Lớp 4, Cổng dựa vào mốc nhãn sạch Golden-Seed, và 70.32% vẫn thấp hơn 74.43% của mô hình học trò học trực tiếp. Tổn hao chuyển đổi UPS 1.5% mới được ghi lại chứ chưa trừ vào thông lượng. Thời gian chạy C++ so với Python chưa công bằng hoàn toàn vì thời gian Python có tính cả khởi động trình thông dịch và nạp NumPy.
