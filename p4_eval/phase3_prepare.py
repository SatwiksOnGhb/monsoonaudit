"""Phase 3 inputs: the claims and evidence for the labelled Karnataka claims (P1's 60).

    python -m p4_eval.phase3_prepare

Reads ONLY which items P1 labelled (item_id column) and the key's claim_id column. The label values are never
read here, and the agents never see them. Writes runs/phase3/inputs/:
  claim_ids.json        the claim ids to run (base ids, no ~Crop suffix)
  districts.json        census codes of their districts
  claims_ka60.csv       one row per claim, for the single-AI version (A)
  evidence_ka60.jsonl   the evidence the Investigator gathered in the normal Karnataka run, merged per claim (for A)
  meta.json             counts (expected checks per agent run)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("AGENT_TOOLS", "p2")
os.environ.setdefault("AGENT_P2_DATA", "data/p2_karnataka")

LABEL_DIR = ROOT.parent / "p5_scoring" / "karnataka_labels_2026-12-06"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=str(LABEL_DIR / "labelling_key_PRIVATE.csv"))
    ap.add_argument("--labels", default=str(LABEL_DIR / "labels_karnataka_P1.csv"))
    ap.add_argument("--normal", default="runs/ka_normal/karnataka")
    ap.add_argument("--out", default="runs/phase3/inputs")
    a = ap.parse_args(argv)
    from src.agents import adapters
    from src.agents import run as R

    key = pd.read_csv(a.key, dtype=str)
    done = set(pd.read_csv(a.labels, dtype=str, usecols=["item_id"])["item_id"])  # ids only, not the labels
    key = key[key["item_id"].isin(done)]
    ids = sorted(set(key["claim_id"]))
    district = dict(zip(key["claim_id"], key["district"]))
    codes = adapters.list_districts("karnataka")

    claims, found = {}, {}
    for code in codes:
        for c in R.load_claims(code, False, None):
            base = c["claim_id"].split("~")[0]
            if base in ids:
                claims.setdefault(base, []).append(c)
                found[base] = code
    missing = [i for i in ids if i not in claims]
    if missing:
        raise SystemExit(f"{len(missing)} claim ids not found in the Karnataka claim files: {missing[:5]}")
    checks = sum(len(v) for v in claims.values())

    evidence = defaultdict(list)
    seen_checks = defaultdict(set)
    for f in sorted(Path(a.normal).glob("*/verdicts_agents.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            v = json.loads(line)
            base = v["claim_id"].split("~")[0]
            if base not in claims or v.get("verifier") == "error":
                continue
            k = len(seen_checks[base]) + 1
            seen_checks[base].add(v["claim_id"])
            for e in v.get("evidence", []):
                evidence[base].append({"id": f"k{k}_{e.get('call_id')}", "tool": e.get("tool"),
                                       "args": e.get("args"), "output": e.get("value")})
    no_ev = [i for i in ids if i not in evidence]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "claim_ids.json").write_text(json.dumps(ids, indent=1), encoding="utf-8")
    (out / "districts.json").write_text(json.dumps(sorted(set(found.values()))), encoding="utf-8")
    pd.DataFrame([{"claim_id": i, "claim_type": claims[i][0].get("claim_type"), "claim_text": claims[i][0].get("text"),
                   "district": district.get(i, ""), "census_code_2011": found[i]} for i in ids]
                 ).to_csv(out / "claims_ka60.csv", index=False)
    with (out / "evidence_ka60.jsonl").open("w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"claim_id": i, "evidence": evidence.get(i, [])}, ensure_ascii=False) + "\n")
    meta = {"claims": len(ids), "checks": checks, "districts": len(set(found.values())),
            "claims_without_normal_run_evidence": no_ev}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
