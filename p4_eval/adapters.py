"""Convert each system's raw output into the shared predictions format.

Usage (one call per system, then concatenate):
    python -m p4_eval.adapters agents  outputs_eval_14b/eval/eval_labels_agents.csv E4_full  preds_E4.csv
    python -m p4_eval.adapters agents  outputs_noverifier/eval/eval_labels_agents.csv E3_agents_no_verifier preds_E3.csv
    python -m p4_eval.adapters rules   p2_rule_labels.csv E1_rules preds_E1.csv
    python -m p4_eval.adapters generic single_llm_out.csv E2_single_llm preds_E2.csv
    python -m p4_eval.adapters merge preds_E1.csv preds_E2.csv preds_E3.csv preds_E4.csv predictions.csv

Column guesses below match the files described in the work log
(eval_id / label / reason). If a teammate's file uses other names, pass
--id-col / --label-col instead of editing code.
"""
from __future__ import annotations

import argparse

import pandas as pd

from .schemas import SYSTEMS, normalize_label

ID_CANDIDATES = ("claim_id", "eval_id", "id")
LABEL_CANDIDATES = ("label", "final_label", "verdict", "pred")


def _pick(df, given, candidates, what):
    if given:
        return given
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"cannot find {what} column in {list(df.columns)}; pass it explicitly")


def convert(path, system, id_col=None, label_col=None, run_id=0) -> pd.DataFrame:
    if system not in SYSTEMS:
        raise ValueError(f"system must be one of {SYSTEMS}")
    df = pd.read_csv(path, dtype=str)
    ic = _pick(df, id_col, ID_CANDIDATES, "id")
    lc = _pick(df, label_col, LABEL_CANDIDATES, "label")
    out = pd.DataFrame({"system": system, "claim_id": df[ic].astype(str),
                        "label": df[lc].map(normalize_label), "run_id": run_id})
    # "contradicted/plan_figure" style labels carry the reason inside the label
    if "reason" in df.columns:
        out["reason"] = df["reason"]
    else:
        out["reason"] = df[lc].str.split("/").str[1]
    for opt in ("cited_ids", "citations_valid", "latency_s"):
        if opt in df.columns:
            out[opt] = df[opt]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["agents", "rules", "generic", "merge"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--id-col")
    ap.add_argument("--label-col")
    ap.add_argument("--run-id", type=int, default=0)
    a = ap.parse_args(argv)
    if a.kind == "merge":
        *ins, dst = a.args
        pd.concat([pd.read_csv(p, dtype={"claim_id": str}) for p in ins]).to_csv(dst, index=False)
        return
    src, system, dst = a.args
    convert(src, system, a.id_col, a.label_col, a.run_id).to_csv(dst, index=False)


if __name__ == "__main__":
    main()
