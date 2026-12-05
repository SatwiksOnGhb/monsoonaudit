"""Pure calculations for the dashboard (no Streamlit, no database). Everything here is unit-tested in tests/test_dashboard_calc.py.

The definitions follow contracts/decision_rules.md and p4_eval/metrics.py; the tests compare the two.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

LABELS = ("supported", "contradicted", "not_enough_evidence")
MIN_DECIDED = 5            # a district gets a freshness score only with at least this many decided verdicts
OLD_YEARS = (1981, 2010)   # rainfall baseline
RECENT_YEARS = (2011, 2025)
DEFICIENT_FRACTION = 0.8   # a recent year is deficient when June-September rain < 80% of the baseline mean
CROP_OLD = ("2010-11", "2012-13")     # crop windows used by the rules (contracts/decision_rules.md)
CROP_RECENT = ("2020-21", "2022-23")


# --------------------------------------------------------------------------- verdict counts
def decided(supported, contradicted) -> int:
    return int(supported or 0) + int(contradicted or 0)


def freshness(supported, contradicted, min_decided: int = MIN_DECIDED):
    """supported / (supported + contradicted) * 100, or None with fewer than `min_decided` decided verdicts."""
    d = decided(supported, contradicted)
    if d < min_decided:
        return None
    return 100.0 * int(supported) / d


def confidence(not_enough_evidence, total):
    """Share of verdicts with not enough evidence: under 20% high, up to 40% medium, else low."""
    if not total:
        return None
    share = 100.0 * int(not_enough_evidence or 0) / int(total)
    return "high" if share < 20 else ("medium" if share <= 40 else "low")


def share(part, whole):
    return None if not whole else 100.0 * float(part) / float(whole)


def pct_change(old, new):
    if old is None or new is None or pd.isna(old) or pd.isna(new) or old == 0:
        return None
    return 100.0 * (float(new) / float(old) - 1)


# --------------------------------------------------------------------------- rainfall
def rainfall_summary(series: pd.DataFrame, old=OLD_YEARS, recent=RECENT_YEARS, fraction=DEFICIENT_FRACTION) -> dict:
    """Old / recent mean of a June-September series (columns year, jjas_mm), change and deficient years.

    Mirrors the SQL view v_rainfall_rule: deficient = a recent year strictly below `fraction` of the old mean.
    """
    s = series.dropna(subset=["jjas_mm"])
    o = s[(s["year"] >= old[0]) & (s["year"] <= old[1])]
    r = s[(s["year"] >= recent[0]) & (s["year"] <= recent[1])]
    old_mean = float(o["jjas_mm"].mean()) if len(o) else None
    recent_mean = float(r["jjas_mm"].mean()) if len(r) else None
    deficient = []
    if old_mean is not None:
        deficient = [int(y) for y, v in zip(r["year"], r["jjas_mm"]) if float(v) < fraction * old_mean]
    return {"old_mean": old_mean, "recent_mean": recent_mean, "change_pct": pct_change(old_mean, recent_mean),
            "deficient_years": deficient, "n_old": int(len(o)), "n_recent": int(len(r)),
            "threshold_mm": None if old_mean is None else fraction * old_mean}


# --------------------------------------------------------------------------- crops
def crop_year_start(crop_year) -> int | None:
    """'2010-2011' or '2010-11' -> 2010."""
    m = re.match(r"\s*(\d{4})", str(crop_year))
    return int(m.group(1)) if m else None


def crop_window_means(df: pd.DataFrame, value_col: str, old=CROP_OLD, recent=CROP_RECENT) -> dict:
    """Mean of `value_col` over the old and recent crop-year windows. df needs columns start_year and `value_col`."""
    lo_o, hi_o = crop_year_start(old[0]), crop_year_start(old[1])
    lo_r, hi_r = crop_year_start(recent[0]), crop_year_start(recent[1])
    o = df[(df["start_year"] >= lo_o) & (df["start_year"] <= hi_o)][value_col].dropna()
    r = df[(df["start_year"] >= lo_r) & (df["start_year"] <= hi_r)][value_col].dropna()
    om = float(o.mean()) if len(o) else None
    rm = float(r.mean()) if len(r) else None
    return {"old": om, "recent": rm, "change_pct": pct_change(om, rm), "n_old": int(len(o)), "n_recent": int(len(r))}


# --------------------------------------------------------------------------- classification metrics
def _codes(values, labels=LABELS):
    idx = {l: i for i, l in enumerate(labels)}
    return np.array([idx.get(v, -1) for v in values], dtype=int)


def _macro_f1_batch(g: np.ndarray, p: np.ndarray, n_labels: int) -> np.ndarray:
    """Macro-F1 for each row of g/p (shape (B, n)). Only classes present in that row's gold count; zero division gives 0."""
    f1s, present = [], []
    for c in range(n_labels):
        gc, pc = g == c, p == c
        tp = (gc & pc).sum(axis=1).astype(float)
        fp = (~gc & pc).sum(axis=1).astype(float)
        fn = (gc & ~pc).sum(axis=1).astype(float)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
        f1s.append(f1)
        present.append((tp + fn) > 0)
    f1s, present = np.stack(f1s), np.stack(present)
    cnt = present.sum(axis=0)
    return np.where(cnt > 0, (f1s * present).sum(axis=0) / np.maximum(cnt, 1), 0.0)


def macro_f1(gold, pred, labels=LABELS) -> float:
    g, p = _codes(gold, labels)[None, :], _codes(pred, labels)[None, :]
    return float(_macro_f1_batch(g, p, len(labels))[0])


def accuracy(gold, pred) -> float:
    gold, pred = np.asarray(gold), np.asarray(pred)
    return float((gold == pred).mean()) if len(gold) else 0.0


def bootstrap_ci(gold, pred, metric: str = "macro_f1", n_boot: int = 2000, seed: int = 0, alpha: float = 0.05, labels=LABELS):
    """Percentile bootstrap CI, same resampling as p4_eval.stats.bootstrap_ci (same seed gives the same draws)."""
    g_all, p_all = _codes(gold, labels), _codes(pred, labels)
    n = len(g_all)
    if n == 0:
        return (None, None)
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.integers(0, n, n) for _ in range(n_boot)])
    g, p = g_all[idx], p_all[idx]
    vals = _macro_f1_batch(g, p, len(labels)) if metric == "macro_f1" else (g == p).mean(axis=1)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact binomial CI (same as p4_eval.metrics.clopper_pearson). Needs scipy; returns None if it is not installed."""
    if n == 0:
        return (0.0, 1.0)
    try:
        from scipy.stats import beta
    except ImportError:  # pragma: no cover
        return None
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def abstention_summary(gold, pred) -> dict:
    """Answered = supported or contradicted. wrong_confident = answered and wrong."""
    gold, pred = np.asarray(gold), np.asarray(pred)
    answered = pred != "not_enough_evidence"
    n, n_ans = len(pred), int(answered.sum())
    wrong = int((answered & (pred != gold)).sum())
    return {"n": n, "answered": n_ans, "abstained": n - n_ans, "wrong_confident": wrong,
            "coverage_pct": None if not n else 100.0 * n_ans / n,
            "selective_accuracy_pct": None if not n_ans else 100.0 * float((pred[answered] == gold[answered]).mean()),
            "wrong_confident_ci": clopper_pearson(wrong, n_ans)}


def system_scores(gold, pred, n_boot: int = 2000) -> dict:
    """Accuracy and macro-F1 with 95% bootstrap CIs plus abstention numbers, for one system on one answer key."""
    acc_ci = bootstrap_ci(gold, pred, "accuracy", n_boot)
    f1_ci = bootstrap_ci(gold, pred, "macro_f1", n_boot)
    out = {"n": int(len(gold)), "accuracy": accuracy(gold, pred), "accuracy_lo": acc_ci[0], "accuracy_hi": acc_ci[1],
           "macro_f1": macro_f1(gold, pred), "macro_f1_lo": f1_ci[0], "macro_f1_hi": f1_ci[1]}
    out.update(abstention_summary(gold, pred))
    return out
