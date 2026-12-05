"""Export the agent runner's eval output into p4_eval's formats.

    python -m p4_eval.export_agents claims  data/processed/eval/eval_claims_draft.jsonl  p4_work/eval_claims.csv
    python -m p4_eval.export_agents evidence outputs_eval_14b/eval/verdicts_agents.jsonl p4_work/evidence.jsonl
    python -m p4_eval.export_agents preds   outputs_eval_14b/eval/verdicts_agents.jsonl E4_full p4_work/preds_E4.csv

claims   -> one row per eval_id (claim_id = eval_id) for the split and the E2 baseline
evidence -> per eval_id, every tool result the Investigator gathered (all checks of
            that claim; call IDs prefixed k<check>_ so they stay unique)
preds    -> one row per eval_id with the runner's roll-up rule
            (contradicted if any check is, supported if all are, else not_enough_evidence),
            total seconds, and citations_valid (every cited ID exists in that check's evidence)
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import pandas as pd

from .schemas import normalize_label


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def export_claims(src, dst):
    rows = []
    for c in _read_jsonl(src):
        rows.append({"claim_id": c["eval_id"], "claim_type": c.get("claim_type"),
                     "claim_text": c.get("statement"), "district": c.get("district"),
                     "state": c.get("state"), "census_code_2011": c.get("census_code_2011"),
                     "source_claim_id": c.get("claim_id"), "check_status": c.get("check_status")})
    df = pd.DataFrame(rows).drop_duplicates("claim_id")
    df.to_csv(dst, index=False)
    return df


def _by_eval(verdicts):
    g = defaultdict(list)
    for v in verdicts:
        if v.get("eval_id"):
            g[v["eval_id"]].append(v)
    return g


def export_evidence(src, dst):
    groups = _by_eval(_read_jsonl(src))
    with open(dst, "w", encoding="utf-8") as f:
        for eid, checks in groups.items():
            ev = []
            for k, v in enumerate(checks, 1):
                for e in v.get("evidence", []):
                    ev.append({"id": f"k{k}_{e.get('call_id')}", "tool": e.get("tool"),
                               "args": e.get("args"), "output": e.get("value")})
            f.write(json.dumps({"claim_id": eid, "evidence": ev}, ensure_ascii=False) + "\n")
    return len(groups)


def rollup(labels):
    labels = [normalize_label(x) for x in labels]
    if "CONTRADICTED" in labels:
        return "CONTRADICTED"
    if labels and all(x == "SUPPORTED" for x in labels):
        return "SUPPORTED"
    return "INSUFFICIENT"


def export_preds(src, system, dst):
    rows = []
    for eid, checks in _by_eval(_read_jsonl(src)).items():
        label = rollup([v["label"] for v in checks])
        reasons = {v.get("reason") for v in checks if normalize_label(v["label"]) == "CONTRADICTED"} - {None}
        cited_ok = []
        for v in checks:
            ids = {e.get("call_id") for e in v.get("evidence", [])}
            cited = v.get("cited_call_ids") or []
            if normalize_label(v["label"]) != "INSUFFICIENT":
                cited_ok.append(bool(cited) and set(cited) <= ids)
        rows.append({"system": system, "claim_id": eid, "label": label, "run_id": 0,
                     "reason": ";".join(sorted(reasons)) or None,
                     "citations_valid": int(all(cited_ok)) if cited_ok else None,
                     "latency_s": round(sum(v.get("seconds") or 0 for v in checks), 2),
                     "n_checks": len(checks),
                     "verifier": ";".join(sorted({str(v.get("verifier")) for v in checks}))})
    df = pd.DataFrame(rows)
    df.to_csv(dst, index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["claims", "evidence", "preds"])
    ap.add_argument("args", nargs="+")
    a = ap.parse_args(argv)
    if a.kind == "claims":
        print(len(export_claims(*a.args)), "claims")
    elif a.kind == "evidence":
        print(export_evidence(*a.args), "claims with evidence")
    else:
        src, system, dst = a.args
        print(export_preds(src, system, dst)["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
