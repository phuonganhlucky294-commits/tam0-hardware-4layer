#!/usr/bin/env python3
"""Layer 4 distillation verification gate benchmark.

CONTROLLED SYNTHETIC SIMULATION ON CPU (NumPy).

Same structured modular-arithmetic task as Layer 3 (mod 11, easy 1-hop / hard
2-hop, Fourier-feature inputs), strictly disjoint train/val/test (seed 42).

Teacher: larger looped core (hidden 96, k=2), trained on clean train labels.
Student: smaller unlooped core (hidden 24, k=1).
Compared:
  * Direct student training (hard labels).
  * Naive distillation from the teacher, where 20% of teacher batches are
    poisoned/drifted (teacher targets cyclically shifted by +3 mod 11), no gate.
  * Distillation + Layer 4 Verification Gate:
      - confidence/KL anomaly check: KL(teacher batch distribution || Golden-Seed
        label anchor of the batch, smoothed one-hot of the trusted clean labels);
        reject if above a threshold calibrated on clean teacher batches;
      - held-out val-loss guard: apply candidate update on a shadow copy,
        reject if clean val loss rises by more than a tolerance vs current;
      - Golden-Seed rollback: rejected updates are discarded and the student
        stays at (rolls back to) its last accepted weights.
"""
from __future__ import annotations

import copy
import time

import numpy as np

import layer3_dynamic_looping as L3

SEED = 42
M = L3.M
POISON_FRAC = 0.20
POISON_SHIFT = 3
STUDENT_H = 24
TEACHER_H = 96
EPOCHS = 150
BATCH = 64
LR = 3e-3
WD = 0.01
DISTILL_T = 2.0
KL_QUANTILE = 0.99
VAL_TOL = 0.01


def softmax_T(z, T=1.0):
    z = z / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def student_logits(p, X):
    return L3.logits_at(p, L3.forward(p, X, 1)[1])


def teacher_logits(p, X):
    return L3.logits_at(p, L3.forward(p, X, 2)[2])


def grads_from_dlogits(p, X, dl):
    hs = L3.forward(p, X, 1)
    g = {k: np.zeros_like(v) for k, v in p.items()}
    g["Wo"] += hs[1].T @ dl
    g["bo"] += dl.sum(axis=0)
    dh = dl @ p["Wo"].T
    a = np.tanh(hs[0] @ p["Wc"] + p["bc"])
    da = dh * (1 - a ** 2)
    g["Wc"] += hs[0].T @ da
    g["bc"] += da.sum(axis=0)
    dh0 = dh + da @ p["Wc"].T
    dz = dh0 * (1 - hs[0] ** 2)
    g["Win"] += X.T @ dz
    g["bin"] += dz.sum(axis=0)
    return g


class Adam:
    def __init__(self, p):
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0

    def step(self, p, g):
        self.t += 1
        for k in p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            p[k] -= LR * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)
            if not k.startswith("b"):
                p[k] -= LR * WD * p[k]

    def state(self):
        return copy.deepcopy((self.m, self.v, self.t))

    def restore(self, s):
        self.m, self.v, self.t = copy.deepcopy(s)


def ce_loss(logits, y):
    pr = softmax_T(logits)
    return float(-np.log(pr[np.arange(len(y)), y] + 1e-12).mean())


def label_anchor(yb, smooth=0.1):
    a = np.full((len(yb), M), smooth / M)
    a[np.arange(len(yb)), yb] += 1.0 - smooth
    return a


def kl_rows(pq, pp):
    return (pq * (np.log(pq + 1e-12) - np.log(pp + 1e-12))).sum(axis=1)


def train_student(mode, teacher, data, seed, poison_flags_rng_seed):
    """mode: 'direct', 'naive', 'gated'."""
    rng = np.random.default_rng(seed)
    prng = np.random.default_rng(poison_flags_rng_seed)
    p = L3.init_params(rng, STUDENT_H)
    opt = Adam(p)
    X, y = data["train"]["X"], data["train"]["y"]
    Xv, yv = data["val"]["X"], data["val"]["y"]
    n = len(y)
    golden = copy.deepcopy(p)  # Golden-Seed reference snapshot (initial student)
    kl_thr = None
    stats = {"poisoned_batches": 0, "poisoned_rejected": 0, "clean_batches": 0, "clean_rejected": 0,
             "rollback_count": 0, "gate_time_s": 0.0, "gate_checks": 0}

    # calibrate KL anomaly threshold on clean teacher batches vs Golden-Seed label anchor
    if mode == "gated":
        vals = []
        for b0 in range(0, n, BATCH):
            xb, yb = X[b0:b0 + BATCH], y[b0:b0 + BATCH]
            tq = softmax_T(teacher_logits(teacher, xb), DISTILL_T)
            vals.append(float(kl_rows(tq, label_anchor(yb)).mean()))
        kl_thr = float(np.quantile(vals, KL_QUANTILE)) * 2.0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for b0 in range(0, n, BATCH):
            ids = order[b0:b0 + BATCH]
            xb, yb = X[ids], y[ids]
            poisoned = False
            if mode == "direct":
                pr = softmax_T(student_logits(p, xb))
                d = pr.copy()
                d[np.arange(len(yb)), yb] -= 1.0
                opt.step(p, grads_from_dlogits(p, xb, d / len(yb)))
                continue
            poisoned = bool(prng.random() < POISON_FRAC)
            tq = softmax_T(teacher_logits(teacher, xb), DISTILL_T)
            if poisoned:
                tq = np.roll(tq, POISON_SHIFT, axis=1)
            if mode == "gated":
                t_start = time.perf_counter()
                reject = float(kl_rows(tq, label_anchor(yb)).mean()) > kl_thr
                if not reject:
                    # held-out val-loss guard on a shadow copy
                    shadow = copy.deepcopy(p)
                    sopt = Adam(shadow)
                    sopt.m, sopt.v, sopt.t = copy.deepcopy((opt.m, opt.v, opt.t))
                    ps = softmax_T(student_logits(shadow, xb), DISTILL_T)
                    sopt.step(shadow, grads_from_dlogits(shadow, xb, (ps - tq) * DISTILL_T / len(yb)))
                    before = ce_loss(student_logits(p, Xv), yv)
                    after = ce_loss(student_logits(shadow, Xv), yv)
                    reject = after > before + VAL_TOL
                stats["gate_time_s"] += time.perf_counter() - t_start
                stats["gate_checks"] += 1
                if poisoned:
                    stats["poisoned_batches"] += 1
                    stats["poisoned_rejected"] += int(reject)
                else:
                    stats["clean_batches"] += 1
                    stats["clean_rejected"] += int(reject)
                if reject:
                    stats["rollback_count"] += 1  # discard candidate, keep last accepted (Golden) weights
                    continue
            ps = softmax_T(student_logits(p, xb), DISTILL_T)
            opt.step(p, grads_from_dlogits(p, xb, (ps - tq) * DISTILL_T / len(yb)))
    return p, stats, kl_thr


def run(seed=SEED):
    data = L3.split_disjoint(seed)
    teacher = L3.train(2, [2], data["train"], seed + 1, epochs=200, d_h=TEACHER_H, wd=0.03)
    te = data["test"]
    t_pred = teacher_logits(teacher, te["X"]).argmax(axis=1)
    res = {"label": "controlled synthetic simulation on CPU (NumPy teacher/student distillation)",
           "seed": seed,
           "split_sizes": {k: len(v["items"]) for k, v in data.items()},
           "teacher_looped_k2_clean_test_acc": round(float((t_pred == te["y"]).mean()), 6),
           "poison_fraction_of_teacher_batches": POISON_FRAC,
           "poison_type": f"teacher target distribution cyclically shifted by +{POISON_SHIFT} mod {M}",
           "systems": {}}

    def acc(p):
        pred = student_logits(p, te["X"]).argmax(axis=1)
        return round(float((pred == te["y"]).mean()), 6)

    p_dir, _, _ = train_student("direct", teacher, data, seed + 2, seed + 3)
    res["systems"]["direct_student"] = {"clean_test_acc": acc(p_dir), "poisoned_batch_rejection_rate": None,
                                        "false_reject_rate": None, "gate_overhead_ms": 0.0, "rollback_count": 0}
    p_naive, _, _ = train_student("naive", teacher, data, seed + 2, seed + 3)
    res["systems"]["naive_distillation_poisoned_no_gate"] = {
        "clean_test_acc": acc(p_naive), "poisoned_batch_rejection_rate": 0.0,
        "false_reject_rate": 0.0, "gate_overhead_ms": 0.0, "rollback_count": 0}
    p_gate, st, kl_thr = train_student("gated", teacher, data, seed + 2, seed + 3)
    res["systems"]["distillation_with_layer4_gate"] = {
        "clean_test_acc": acc(p_gate),
        "poisoned_batch_rejection_rate": round(st["poisoned_rejected"] / max(st["poisoned_batches"], 1), 6),
        "false_reject_rate": round(st["clean_rejected"] / max(st["clean_batches"], 1), 6),
        "gate_overhead_ms": round(1000.0 * st["gate_time_s"] / max(st["gate_checks"], 1), 6),
        "gate_total_ms": round(1000.0 * st["gate_time_s"], 3),
        "rollback_count": st["rollback_count"],
        "poisoned_batches": st["poisoned_batches"], "clean_batches": st["clean_batches"],
        "kl_anomaly_threshold": round(kl_thr, 6)}
    res["_splits_items"] = {k: [list(i) for i in v["items"]] for k, v in data.items()}
    return res


if __name__ == "__main__":
    import json
    r = run()
    r.pop("_splits_items")
    print(json.dumps(r, indent=2))
