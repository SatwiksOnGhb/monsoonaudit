"""Wrong numbers per 100 claims, counted the same way for every LLM system.

    python -m p4_eval.wrong_numbers --out wn.csv \
        --verdicts E4_full=<verdicts_agents.jsonl> --verdicts E3_agents_no_verifier=<...jsonl> \
        --e2 preds_E2.csv --evidence evidence.jsonl

A number in an explanation is wrong if it matches nothing in: any tool output gathered for that
claim, the claim itself, the decision rules, or the rule-defined gaps (agents.verifier.allowed_numbers).
It does not test whether the explanation cited the right call (see citation accuracy).
Rules only (E1) writes no explanation, so it has no row.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.agents import adapters
from src.agents.numbers import flatten_numbers, matches, numbers_in_text
from src.agents.verifier import allowed_numbers

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data/processed/eval/eval_claims_draft.jsonl"


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bad_numbers(text: str, claims: list[dict], evidence: list[dict], rules: str) -> list[float]:
    allowed = flatten_numbers(rules)
    for c in claims:
        allowed += allowed_numbers(c, evidence)
    text = re.sub(r"\[?\bk\d+_c\d+\b\]?", " ", str(text))  # E2's call ids are not claimed numbers
    return [x for x in numbers_in_text(text) if not matches(x, allowed)]


def row(system, per_claim: dict) -> dict:
    n = len(per_claim)
    total = sum(per_claim.values())
    return {"system": system, "claims": n, "wrong_numbers": total,
            "wrong_per_100_claims": round(100 * total / n, 2) if n else 0.0,
            "claims_with_a_wrong_number": sum(v > 0 for v in per_claim.values())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", action="append", default=[], metavar="SYSTEM=FILE")
    ap.add_argument("--e2")
    ap.add_argument("--evidence")
    ap.add_argument("--rules", default=str(ROOT / "contracts/decision_rules.md"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rules = Path(a.rules).read_text(encoding="utf-8")
    claims = adapters.convert_claims(jsonl(EVAL))
    by_claim = {c["claim_id"]: c for c in claims}
    by_eval = defaultdict(list)
    for c in claims:
        by_eval[c.get("eval_id")].append(c)
    rows = []
    for spec in a.verdicts:
        system, path = spec.split("=", 1)
        per = defaultdict(int)
        for v in jsonl(path):
            c = by_claim[v["claim_id"]]  # unknown claim id = wrong file: fail loudly
            per[v["eval_id"]] += len(bad_numbers(v.get("explanation", ""), [c], v.get("evidence", []), rules))
        rows.append(row(system, per))
    if a.e2:
        if not a.evidence:
            raise SystemExit("--e2 needs --evidence")
        ev = {d["claim_id"]: [{**e, "value": e.get("output")} for e in d["evidence"]] for d in jsonl(a.evidence)}
        preds = pd.read_csv(a.e2, dtype={"claim_id": str})
        if "explanation" not in preds.columns:
            raise SystemExit(f"{a.e2} has no explanation column: re-run E2")
        per = {r["claim_id"]: len(bad_numbers(r["explanation"] if pd.notna(r["explanation"]) else "",
                                              by_eval[r["claim_id"]], ev.get(r["claim_id"], []), rules))
               for r in preds.to_dict("records")}
        rows.append(row("E2_single_llm", per))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
