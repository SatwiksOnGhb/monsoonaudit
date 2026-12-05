"""Make the frozen dev / test split and record a fingerprint of it.

    python -m p4_eval.split eval_claims.csv --dev 50 --out splits/

Dev claims are used ONLY for prompt tuning. The test claims' SHA-256 is
written to splits/FROZEN.txt; quote it in the paper so the split can be
shown to be unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


def make_split(df: pd.DataFrame, n_dev=50, strat_col="claim_type", seed=42):
    """Stratified by claim type so every type appears in both parts."""
    frac = n_dev / len(df)
    dev_idx = []
    for _, g in df.groupby(strat_col):
        dev_idx += list(g.sample(max(1, round(len(g) * frac)), random_state=seed).index)
    dev = df.loc[dev_idx]
    test = df.drop(dev.index)
    return dev.reset_index(drop=True), test.reset_index(drop=True)


def fingerprint(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("claims")
    ap.add_argument("--dev", type=int, default=50)
    ap.add_argument("--id-col", default="claim_id")
    ap.add_argument("--strat-col", default="claim_type")
    ap.add_argument("--out", default="splits")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.claims, dtype={a.id_col: str})
    dev, test = make_split(df, a.dev, a.strat_col)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev.to_csv(out / "dev.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    fp = fingerprint(test[a.id_col])
    (out / "FROZEN.txt").write_text(f"test claims: {len(test)}\nsha256: {fp}\n")
    print(f"dev={len(dev)} test={len(test)} sha256={fp}")


if __name__ == "__main__":
    main()
