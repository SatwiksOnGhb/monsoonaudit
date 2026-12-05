"""Paired statistics for comparing systems on the same claims."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import binomtest

from .metrics import accuracy, macro_f1


def bootstrap_ci(gold, pred, metric=macro_f1, n_boot=2000, seed=0, alpha=0.05):
    gold, pred = np.asarray(gold), np.asarray(pred)
    rng = np.random.default_rng(seed)
    n = len(gold)
    vals = [metric(gold[i], pred[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(gold, pred_a, pred_b, metric=macro_f1, n_boot=2000, seed=0, alpha=0.05):
    """CI for metric(A) - metric(B), resampling the same claims for both."""
    gold, a, b = map(np.asarray, (gold, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(gold)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(metric(gold[i], a[i]) - metric(gold[i], b[i]))
    return (float(metric(gold, a) - metric(gold, b)),
            float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2)))


def mcnemar_exact(gold, pred_a, pred_b):
    """Exact McNemar on correctness. b = A right & B wrong, c = A wrong & B right."""
    gold, a, b = map(np.asarray, (gold, pred_a, pred_b))
    ra, rb = a == gold, b == gold
    n01, n10 = int((ra & ~rb).sum()), int((~ra & rb).sum())
    p = 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p": float(p)}


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for k, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - k) * p))
        out[name] = running
    return out


def compare_all(gold, preds_by_system: dict, key_pair=("E3_agents_no_verifier", "E4_full")):
    """Pairwise McNemar + Holm, and bootstrap macro-F1 difference for every pair."""
    rows, pv = [], {}
    for x, y in combinations(preds_by_system, 2):
        mc = mcnemar_exact(gold, preds_by_system[x], preds_by_system[y])
        d, lo, hi = paired_bootstrap_diff(gold, preds_by_system[x], preds_by_system[y])
        name = f"{x} vs {y}"
        pv[name] = mc["p"]
        rows.append({"pair": name, "key_comparison": {x, y} == set(key_pair),
                     "macro_f1_diff": d, "diff_ci_lo": lo, "diff_ci_hi": hi, **mc})
    adj = holm(pv)
    for r in rows:
        r["p_holm"] = adj[r["pair"]]
    return rows
