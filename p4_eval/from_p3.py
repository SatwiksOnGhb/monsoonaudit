"""Turn Person 3's files into the inputs of p4_eval.evaluate.

    python -m p4_eval.from_p3 --eval-set eval_set_draft.csv --out ../p5_scoring
    python -m p4_eval.from_p3 --eval-set eval_set_draft.csv --final final_labels_real.csv --out ../p5_scoring

writes
  planted.csv       claim_id (= eval_id), error_type, expected_label, expected_reason
  human_labels.csv  claim_id (= eval_id), claim_type, final_label, basis   (only with --final)

In P3's files claim_id is the SOURCE claim; system predictions are keyed by eval_id.
Every label row is checked against the eval set, and planted claims never enter the real file.
Keep the output outside the agent code folders (src/, data/processed): the agents must never see an answer file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _read(path, cols):
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df["eval_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate eval_id")
    return df


def planted_from(eval_set: pd.DataFrame) -> pd.DataFrame:
    p = eval_set[eval_set["source"] == "planted"]
    return p[["eval_id", "error_type", "expected_label", "expected_reason"]].rename(columns={"eval_id": "claim_id"})


def human_from(final: pd.DataFrame, eval_set: pd.DataFrame) -> pd.DataFrame:
    key = eval_set.set_index("eval_id")
    for r in final.to_dict("records"):
        e = r["eval_id"]
        if e not in key.index or key.loc[e, "source"] != "real":
            raise ValueError(f"{e}: not a real claim of this eval set")
        if r["claim_id"] != key.loc[e, "claim_id"] or r["claim_type"] != key.loc[e, "claim_type"]:
            raise ValueError(f"{e}: label was given to a different claim ({r['claim_id']})")
    out = final.rename(columns={"label": "final_label"})
    out = out.drop(columns=["claim_id"]).rename(columns={"eval_id": "claim_id"})
    return out[[c for c in ("claim_id", "claim_type", "final_label", "basis") if c in out.columns]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", required=True, help="P3's eval_set_draft.csv (answer key)")
    ap.add_argument("--final", help="P3's final_labels_real.csv (from p3.adjudicate final)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    es = _read(a.eval_set, ["eval_id", "source", "claim_id", "claim_type", "error_type", "expected_label",
                            "expected_reason"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    planted = planted_from(es)
    planted.to_csv(out / "planted.csv", index=False)
    print(f"planted.csv: {len(planted)} claims")
    if a.final:
        human = human_from(_read(a.final, ["eval_id", "claim_id", "claim_type", "label"]), es)
        human.to_csv(out / "human_labels.csv", index=False)
        n_real = int((es["source"] == "real").sum())
        print(f"human_labels.csv: {len(human)} of {n_real} real claims"
              + ("" if len(human) == n_real else "  <-- NOT all labelled yet"))


if __name__ == "__main__":
    main()
