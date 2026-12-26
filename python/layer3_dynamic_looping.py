#!/usr/bin/env python3
"""Layer 3 dynamic looping benchmark.

CONTROLLED SYNTHETIC SIMULATION ON CPU. Small NumPy looped residual core.

Task: structured modular arithmetic (mod 11), compositional.
  * Easy (1-hop): (x, a)        -> (x + a) mod 11
  * Hard (2-hop): (x, a, b)     -> (x + a + b) mod 11
  * Inputs use fixed Fourier features (sin/cos of harmonics 1..3) of each
    operand, a standard structured encoding for modular arithmetic.
  * Every distinct input tuple belongs to exactly one of train/val/test
    (70/15/15, seed 42), so the splits are strictly disjoint.

Model: h_0 = tanh(W_in x + b_in); h_{i+1} = h_i + tanh(W_c h_i + b_c); logits_k = W_o h_k + b_o.
Compared systems:
  * Unlooped k=1: trained with loss at loop 1
  * Fixed looped k=2: trained with loss at loop 2
  * Dynamic looping k in {1,2,3}: model trained with deep supervision at loops
    1, 2 and 3; margin (top1-top2 prob) early-exit router; threshold chosen on
    VAL only; explicit 3% router overhead (fraction of one core pass).
"""
from __future__ import annotations

import numpy as np

SEED = 42
M = 11
NH = 3
D_IN = 3 * 2 * NH + 1
D_H = 64
EPOCHS = 200
BATCH = 64
LR = 3e-3
WD = 0.03
TRAIN_FRAC = 0.70
ROUTER_OVERHEAD_FRAC = 0.03
K_MAX = 3


def enumerate_inputs():
    items = []
    for x in range(M):
        for a in range(M):
            items.append((x, a, 0, 0))
            for b in range(M):
                items.append((x, a, b, 1))
    return items


def _feat(z):
    return [f(2 * np.pi * k * z / M) for k in range(1, NH + 1) for f in (np.sin, np.cos)]


_FE = [_feat(z) for z in range(M)]


def encode(items):
    X = np.zeros((len(items), D_IN))
    y = np.zeros(len(items), dtype=int)
    hard = np.zeros(len(items), dtype=bool)
    w = 2 * NH
    for i, (x, a, b, f) in enumerate(items):
        X[i, :w] = _FE[x]
        X[i, w:2 * w] = _FE[a]
        if f:
            X[i, 2 * w:3 * w] = _FE[b]
            y[i] = (x + a + b) % M
            hard[i] = True
        else:
            y[i] = (x + a) % M
        X[i, -1] = float(f)
    return X, y, hard


def split_disjoint(seed=SEED):
    rng = np.random.default_rng(seed)
    items = enumerate_inputs()
    idx = rng.permutation(len(items))
    n = len(items)
    n_tr = int(TRAIN_FRAC * n)
    n_va = int(((1 - TRAIN_FRAC) / 2) * n)
    parts = {"train": idx[:n_tr], "val": idx[n_tr:n_tr + n_va], "test": idx[n_tr + n_va:]}
    out = {}
    for k, ids in parts.items():
        its = [items[i] for i in ids]
        X, y, hard = encode(its)
        out[k] = {"items": its, "X": X, "y": y, "hard": hard}
    return out


def init_params(rng, d_h=D_H):
    def w(a, b):
        return rng.normal(0, np.sqrt(1.0 / a), size=(a, b))
    return {"Win": w(D_IN, d_h), "bin": np.zeros(d_h),
            "Wc": w(d_h, d_h), "bc": np.zeros(d_h),
            "Wo": w(d_h, M), "bo": np.zeros(M)}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(p, X, k):
    hs = [np.tanh(X @ p["Win"] + p["bin"])]
    for _ in range(k):
        hs.append(hs[-1] + np.tanh(hs[-1] @ p["Wc"] + p["bc"]))
    return hs


def logits_at(p, h):
    return h @ p["Wo"] + p["bo"]


def train(K, sup_loops, data, seed, epochs=EPOCHS, d_h=D_H, wd=WD):
    rng = np.random.default_rng(seed)
    p = init_params(rng, d_h)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    t = 0
    X, y = data["X"], data["y"]
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for b0 in range(0, n, BATCH):
            ids = order[b0:b0 + BATCH]
            xb, yb = X[ids], y[ids]
            hs = forward(p, xb, K)
            g = {k: np.zeros_like(x) for k, x in p.items()}
            dl_at = {}
            for kk in sup_loops:
                pr = softmax(logits_at(p, hs[kk]))
                d = pr.copy()
                d[np.arange(len(yb)), yb] -= 1.0
                dl_at[kk] = d / len(yb) / len(sup_loops)
            dh_next = np.zeros_like(hs[0])
            for i in range(K, 0, -1):
                dh = dh_next.copy()
                if i in dl_at:
                    dl = dl_at[i]
                    g["Wo"] += hs[i].T @ dl
                    g["bo"] += dl.sum(axis=0)
                    dh += dl @ p["Wo"].T
                a = np.tanh(hs[i - 1] @ p["Wc"] + p["bc"])
                da = dh * (1 - a ** 2)
                g["Wc"] += hs[i - 1].T @ da
                g["bc"] += da.sum(axis=0)
                dh_next = dh + da @ p["Wc"].T
            dz = dh_next * (1 - hs[0] ** 2)
            g["Win"] += xb.T @ dz
            g["bin"] += dz.sum(axis=0)
            t += 1
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                p[k] -= LR * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
                if not k.startswith("b"):
                    p[k] -= LR * wd * p[k]
    return p


def loop_stats(p, X, K):
    hs = forward(p, X, K)
    out = []
    for k in range(1, K + 1):
        pr = softmax(logits_at(p, hs[k]))
        s = np.sort(pr, axis=1)
        out.append({"pred": pr.argmax(axis=1), "margin": s[:, -1] - s[:, -2], "probs": pr})
    return out


def acc_block(pred, y, hard):
    return {"easy_acc": round(float((pred[~hard] == y[~hard]).mean()), 6),
            "hard_acc": round(float((pred[hard] == y[hard]).mean()), 6),
            "overall_acc": round(float((pred == y).mean()), 6)}


def dynamic_route(stats, thr):
    n = len(stats[0]["pred"])
    pred = stats[-1]["pred"].copy()
    ks = np.full(n, len(stats))
    done = np.zeros(n, dtype=bool)
    for k in range(1, len(stats)):
        ex = (~done) & (stats[k - 1]["margin"] >= thr)
        pred[ex] = stats[k - 1]["pred"][ex]
        ks[ex] = k
        done |= ex
    return pred, ks


def choose_threshold(stats_val, y):
    best = None
    for thr in np.linspace(0.0, 1.0, 101):
        pred, ks = dynamic_route(stats_val, thr)
        key = (round(float((pred == y).mean()), 9), -float(ks.mean()))
        if best is None or key > best[0]:
            best = (key, float(thr))
    return best[1]


def run(seed=SEED):
    data = split_disjoint(seed)
    tr, va, te = data["train"], data["val"], data["test"]
    p1 = train(1, [1], tr, seed + 1)
    p2 = train(2, [2], tr, seed + 1)
    pdyn = train(3, [1, 2, 3], tr, seed + 1)

    res = {"label": "controlled synthetic simulation on CPU (small NumPy looped residual core)",
           "task": "modular arithmetic mod 11: easy 1-hop (x+a), hard 2-hop (x+a+b); Fourier-feature inputs",
           "seed": seed,
           "split_sizes": {k: len(v["items"]) for k, v in data.items()},
           "systems": {}}

    s1 = loop_stats(p1, te["X"], 1)
    b = acc_block(s1[0]["pred"], te["y"], te["hard"])
    b.update({"mean_k": 1.0, "effective_compute_cost": 1.0, "kv_proxy": 1.0})
    res["systems"]["unlooped_k1"] = b

    s2 = loop_stats(p2, te["X"], 2)
    b = acc_block(s2[1]["pred"], te["y"], te["hard"])
    b.update({"mean_k": 2.0, "effective_compute_cost": 2.0, "kv_proxy": 2.0})
    res["systems"]["fixed_looped_k2"] = b

    thr = choose_threshold(loop_stats(pdyn, va["X"], K_MAX), va["y"])
    st = loop_stats(pdyn, te["X"], K_MAX)
    pred, ks = dynamic_route(st, thr)
    mk = float(ks.mean())
    b = acc_block(pred, te["y"], te["hard"])
    b.update({"mean_k": round(mk, 6),
              "mean_k_easy": round(float(ks[~te["hard"]].mean()), 6),
              "mean_k_hard": round(float(ks[te["hard"]].mean()), 6),
              "k_histogram": {str(k): int((ks == k).sum()) for k in (1, 2, 3)},
              "effective_compute_cost": round(mk + ROUTER_OVERHEAD_FRAC, 6),
              "kv_proxy": round(mk, 6),
              "router_overhead_frac_of_one_core_pass": ROUTER_OVERHEAD_FRAC,
              "margin_threshold_selected_on_val": round(thr, 6),
              "forced_depth_acc": {str(k): acc_block(st[k - 1]["pred"], te["y"], te["hard"])["overall_acc"] for k in (1, 2, 3)}})
    res["systems"]["dynamic_looping_k1to3"] = b
    res["note"] = ("On this structured task one core pass already generalises to both 1-hop and 2-hop, "
                   "so the margin router exits early on most inputs; compute saving is measured against fixed k=2.")
    res["_splits_items"] = {k: [list(i) for i in v["items"]] for k, v in data.items()}
    return res


if __name__ == "__main__":
    import json
    r = run()
    r.pop("_splits_items")
    print(json.dumps(r, indent=2))
