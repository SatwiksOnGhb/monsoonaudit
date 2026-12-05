"""Produce every RQ3 table from three input files.

    python -m p4_eval.evaluate --preds predictions.csv \
        --human human_labels.csv --planted planted.csv --out results/

Real-claim and planted-error results are written separately, never mixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import metrics as M
from .schemas import SYSTEMS, load_human_labels, load_planted, load_predictions
from .stats import bootstrap_ci, compare_all


def _first_run(preds):
    return preds[preds["run_id"] == preds["run_id"].min()]


def _aligned(preds, key_ids, system):
    """Predictions of one system on exactly key_ids. Missing claims are an error."""
    sub = preds[preds["system"] == system].set_index("claim_id")["label"]
    missing = sorted(set(key_ids) - set(sub.index))
    if missing:
        raise ValueError(f"{system}: no prediction for {len(missing)} claims, e.g. {missing[:5]}")
    return sub.loc[list(key_ids)].to_numpy()


def evaluate_real(preds, human, out: Path):
    preds = _first_run(preds)
    gold = human["final_label"].to_numpy()
    ids = human["claim_id"].tolist()
    systems = [s for s in SYSTEMS if s in set(preds["system"])]
    by_sys, rows, err_rows = {}, [], []
    for s in systems:
        p = _aligned(preds, ids, s)
        by_sys[s] = p
        lo, hi = bootstrap_ci(gold, p)
        alo, ahi = bootstrap_ci(gold, p, metric=M.accuracy)
        row = {"system": s, "macro_f1": M.macro_f1(gold, p), "macro_f1_ci": f"[{lo:.3f}, {hi:.3f}]",
               "accuracy": M.accuracy(gold, p), "accuracy_ci": f"[{alo:.3f}, {ahi:.3f}]",
               **M.abstention_summary(gold, p)}
        sp = preds[preds["system"] == s].set_index("claim_id")
        if "citations_valid" in sp.columns and s != "E1_rules":
            row["citation_accuracy"] = float(sp.loc[ids, "citations_valid"].mean())
        if "latency_s" in sp.columns:
            row["median_latency_s"] = float(sp.loc[ids, "latency_s"].median())
        rows.append(row)
        M.per_class(gold, p).assign(system=s).to_csv(out / f"per_class_{s}.csv", index=False)
        M.confusion(gold, p).to_csv(out / f"confusion_{s}.csv")
        wrong = human.assign(pred=p)[p != gold]
        for _, r in wrong.iterrows():
            err_rows.append({"system": s, "claim_id": r["claim_id"], "claim_type": r["claim_type"],
                             "gold": r["final_label"], "pred": r["pred"], "error_category": ""})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "real_claims_summary.csv", index=False)
    pd.DataFrame(compare_all(gold, by_sys)).to_csv(out / "pairwise_tests.csv", index=False)
    # error_category is filled in by hand (onset text, data gap, threshold edge, ...)
    pd.DataFrame(err_rows).to_csv(out / "errors_to_categorise.csv", index=False)
    by_type = []
    for s, p in by_sys.items():
        for t, g in human.assign(pred=p).groupby("claim_type"):
            by_type.append({"system": s, "claim_type": t, "n": len(g),
                            "accuracy": M.accuracy(g["final_label"], g["pred"])})
    pd.DataFrame(by_type).to_csv(out / "accuracy_by_claim_type.csv", index=False)
    return summary


def evaluate_planted(preds, planted, out: Path):
    preds = _first_run(preds)
    rows = []
    for s in [s for s in SYSTEMS if s in set(preds["system"])]:
        sp = preds[preds["system"] == s].set_index("claim_id")
        ids = [i for i in planted["claim_id"] if i in sp.index]
        if not ids:
            continue
        k = planted.set_index("claim_id").loc[ids]
        caught = sp.loc[ids, "label"].to_numpy() == k["expected_label"].to_numpy()
        row = {"system": s, "n": len(ids), "caught": int(caught.sum()), "catch_rate": float(caught.mean())}
        lo, hi = M.clopper_pearson(int(caught.sum()), len(ids))
        row["catch_rate_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        if "expected_reason" in k.columns and "reason" in sp.columns:
            ok = caught & (sp.loc[ids, "reason"].astype(str).to_numpy() == k["expected_reason"].astype(str).to_numpy())
            row["caught_with_right_reason"] = int(ok.sum())
        rows.append(row)
        for et, g in k.assign(c=caught).groupby("error_type"):
            rows.append({"system": s, "error_type": et, "n": len(g), "caught": int(g["c"].sum()),
                         "catch_rate": float(g["c"].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "planted_errors_summary.csv", index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--human")
    ap.add_argument("--planted")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    preds = load_predictions(a.preds)
    report = {}
    if a.human:
        human = load_human_labels(a.human)
        report["n_real_claims"] = len(human)
        if {"label_a", "label_b"} <= set(human.columns):  # else take kappa from P3's p3.score_labels
            both = human.dropna(subset=["label_a", "label_b"])
            if len(both):
                report["kappa_before_adjudication"] = M.cohen_kappa(both["label_a"], both["label_b"])
                report["n_double_labelled"] = len(both)
        print(evaluate_real(preds, human, out).to_string(index=False))
    if a.planted:
        print(evaluate_planted(preds, load_planted(a.planted), out).to_string(index=False))
    cons = M.consistency(preds)
    if not cons.empty:
        cons.to_csv(out / "consistency.csv", index=False)
        print(cons.to_string(index=False))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
