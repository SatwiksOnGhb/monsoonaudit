"""File formats shared with the team, and loaders that check them.

Every file is a CSV. Column names are fixed so that teammates' outputs drop
straight in. See CONTRACTS.md for the human-readable version.
"""
from __future__ import annotations

import pandas as pd

LABELS = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT")
SYSTEMS = ("E1_rules", "E2_single_llm", "E3_agents_no_verifier", "E4_full")

# Raw label spellings seen across the team -> standard label.
_LABEL_MAP = {
    "supported": "SUPPORTED",
    "contradicted": "CONTRADICTED",
    "contradicted/plan_figure": "CONTRADICTED",
    "contradicted/recent_data": "CONTRADICTED",
    "not_enough_evidence": "INSUFFICIENT",
    "not enough evidence": "INSUFFICIENT",
    "insufficient": "INSUFFICIENT",
    "nee": "INSUFFICIENT",
}


def normalize_label(raw) -> str:
    """Map any team spelling to a standard label. Unknown labels raise."""
    key = str(raw).strip().lower()
    if key.upper() in LABELS:
        return key.upper()
    if key in _LABEL_MAP:
        return _LABEL_MAP[key]
    raise ValueError(f"Unknown label {raw!r}; add it to _LABEL_MAP explicitly")


def _require(df: pd.DataFrame, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")


def _unique_ids(df, cols, name):
    dup = df.duplicated(subset=cols, keep=False)
    if dup.any():
        raise ValueError(f"{name}: duplicate rows for {df.loc[dup, cols].head().to_dict('records')}")


def load_predictions(path) -> pd.DataFrame:
    """System outputs. One row per (system, claim_id, run_id).

    Required: system, claim_id, label
    Optional: reason, cited_ids (';'-separated), citations_valid (0/1),
              latency_s, run_id (default 0)
    """
    df = pd.read_csv(path, dtype={"claim_id": str})
    _require(df, ["system", "claim_id", "label"], "predictions")
    df["label"] = df["label"].map(normalize_label)
    if "run_id" not in df.columns:
        df["run_id"] = 0
    bad = set(df["system"]) - set(SYSTEMS)
    if bad:
        raise ValueError(f"predictions: unknown systems {bad}; use {SYSTEMS}")
    _unique_ids(df, ["system", "claim_id", "run_id"], "predictions")
    return df


def load_human_labels(path) -> pd.DataFrame:
    """Human labels on REAL claims.

    Required: claim_id, claim_type, final_label
    Optional: label_a, label_b (the two labellers BEFORE adjudication; blank for
    claims only one person labelled, which is most of them under guide v0.3.1)
    """
    df = pd.read_csv(path, dtype={"claim_id": str})
    _require(df, ["claim_id", "claim_type", "final_label"], "human_labels")
    df["final_label"] = df["final_label"].map(normalize_label)
    for c in ("label_a", "label_b"):
        if c in df.columns:
            df[c] = df[c].map(lambda x: normalize_label(x) if pd.notna(x) and str(x).strip() else None)
    _unique_ids(df, ["claim_id"], "human_labels")
    return df


def load_planted(path) -> pd.DataFrame:
    """Planted-error key (separate benchmark, never mixed with real claims).

    Required: claim_id, error_type, expected_label
    Optional: expected_reason (plan_figure / recent_data)
    """
    df = pd.read_csv(path, dtype={"claim_id": str})
    _require(df, ["claim_id", "error_type", "expected_label"], "planted")
    df["expected_label"] = df["expected_label"].map(normalize_label)
    _unique_ids(df, ["claim_id"], "planted")
    return df
