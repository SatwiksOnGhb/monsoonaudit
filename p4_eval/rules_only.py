#!/usr/bin/env python3
"""Rules-only baseline (E1, no LLM): the guide's standard tool calls + the code rule check
(src/agents/rule_check.py) on the 300 eval claims. Same data and onset code as the agent runs it sits next to.

Usage (reads the project only):  python p4_eval/rules_only.py . <out.csv>
"""
import collections, csv, json, os, sys
root, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, os.path.join(root, "src"))
sys.dont_write_bytecode = True
os.chdir(root)
os.environ["AGENT_TOOLS"] = "p2"
os.environ["AGENT_P2_DATA"] = "data/p2_eval"
from agents import adapters, rule_check
from agents.investigator import default_calls
from p2.tools import correct_pvalues  # fail loudly: without it p-values would go uncorrected

rows = [json.loads(l) for l in open("data/processed/eval/eval_claims_draft.jsonl", encoding="utf-8")]
checks = collections.defaultdict(list)
undecided = []
for cl in adapters.convert_claims(rows):
    if cl.get("check_status") == "nee_by_rule":
        label, reason = "not_enough_evidence", ""
    else:
        evidence = []
        for i, (tool, args) in enumerate(default_calls(cl), 1):
            e = adapters.call_tool(tool, {**args, "code": cl["census_code_2011"]})
            e["call_id"] = f"c{i}"
            evidence.append(e)
        label, why = rule_check.rule_label(cl, evidence)
        if label is None:
            undecided.append((cl["claim_id"], why))
            label = "not_enough_evidence"
        reasons = rule_check.acceptable_reasons(cl, evidence) if label == "contradicted" else set()
        reason = "plan_figure" if "plan_figure" in reasons else ("recent_data" if reasons else "")
    checks[cl["eval_id"]].append((cl["claim_id"], label, reason))

with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["eval_id", "label", "reason", "n_checks", "claim_ids"])
    for eid, vs in checks.items():  # same roll-up as the agent runner
        con = [v for v in vs if v[1] == "contradicted"]
        if con:
            lab, rea = "contradicted", con[0][2]
        else:
            lab, rea = ("supported" if all(v[1] == "supported" for v in vs) else "not_enough_evidence"), ""
        w.writerow([eid, lab, rea, len(vs), ";".join(v[0] for v in vs)])
print("eval ids", len(checks), "| claims without any eval row:", len(rows) - len(checks),
      "| checks the code could not decide:", len(undecided), undecided[:3])
