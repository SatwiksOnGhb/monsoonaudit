"""Classification and abstention metrics for 3-label claim verification."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta

from .schemas import LABELS

ABSTAIN = "INSUFFICIENT"


def confusion(gold, pred) -> pd.DataFrame:
    m = pd.crosstab(pd.Categorical(gold, LABELS), pd.Categorical(pred, LABELS),
                    rownames=["gold"], colnames=["pred"], dropna=False)
    return m.reindex(index=LABELS, columns=LABELS, fill_value=0)


def per_class(gold, pred) -> pd.DataFrame:
    gold, pred = np.asarray(gold), np.asarray(pred)
    rows = []
    for c in LABELS:
        tp = int(((pred == c) & (gold == c)).sum())
        fp = int(((pred == c) & (gold != c)).sum())
        fn = int(((pred != c) & (gold == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"label": c, "precision": p, "recall": r, "f1": f, "support": tp + fn})
    return pd.DataFrame(rows)


def macro_f1(gold, pred) -> float:
    pc = per_class(gold, pred)
    pc = pc[pc["support"] > 0]  # only classes present in gold
    return float(pc["f1"].mean()) if len(pc) else 0.0


def accuracy(gold, pred) -> float:
    gold, pred = np.asarray(gold), np.asarray(pred)
    return float((gold == pred).mean()) if len(gold) else 0.0


def clopper_pearson(k: int, n: int, alpha=0.05):
    """Exact binomial CI. Used e.g. for '0 wrong confident verdicts'."""
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (float(lo), float(hi))


def abstention_summary(gold, pred) -> dict:
    """How often the system abstains, and how good it is when it answers.

    wrong_confident = system gave SUPPORTED/CONTRADICTED and it was wrong.
    """
    gold, pred = np.asarray(gold), np.asarray(pred)
    answered = pred != ABSTAIN
    n, n_ans = len(pred), int(answered.sum())
    wrong_conf = int((answered & (pred != gold)).sum())
    lo, hi = clopper_pearson(wrong_conf, n_ans)
    return {
        "n": n,
        "coverage": n_ans / n if n else 0.0,
        "abstention_rate": 1 - n_ans / n if n else 0.0,
        "selective_accuracy": float((pred[answered] == gold[answered]).mean()) if n_ans else float("nan"),
        "wrong_confident": wrong_conf,
        "wrong_confident_rate_ci_hi": hi,
        # abstained although gold had a real answer
        "over_abstained": int(((pred == ABSTAIN) & (gold != ABSTAIN)).sum()),
    }


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in LABELS)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def consistency(preds: pd.DataFrame) -> pd.DataFrame:
    """For repeated runs: share of claims whose label never changed, per system."""
    multi = preds.groupby(["system", "claim_id"])["label"].agg(["nunique", "size"])
    multi = multi[multi["size"] > 1]
    if multi.empty:
        return pd.DataFrame(columns=["system", "claims_repeated", "fully_consistent"])
    out = multi.groupby("system").agg(claims_repeated=("size", "size"),
                                      fully_consistent=("nunique", lambda s: float((s == 1).mean())))
    return out.reset_index()
