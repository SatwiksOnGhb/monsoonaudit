"""P5 steps 5-7: error analysis, tables per system / per district, charts (PNG + PDF).

Run from the repo root (no LLM, no src/ changes):
    python scoring/p5_analyze.py
Reads  results/eval_30sep/ (from p4_eval.score_final), runs/30sep/, data/p3_keys/
Writes results/eval_30sep/{error_analysis,tables,charts}/
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN = Path("runs/30sep")
KEYS = Path("data/p3_keys")
RES = Path("results/eval_30sep")
ERR, TAB, CH = RES / "error_analysis", RES / "tables", RES / "charts"
for d in (ERR, TAB, CH):
    d.mkdir(parents=True, exist_ok=True)

NORM = {"SUPPORTED": "supported", "CONTRADICTED": "contradicted", "INSUFFICIENT": "not_enough_evidence"}
SYS = ["E1_rules", "E2_single_llm", "E3_agents_no_verifier", "E4_full"]
NAMES = {"E1_rules": "Rules only", "E2_single_llm": "Single LLM", "E3_agents_no_verifier": "Agents, no verifier",
         "E4_full": "Full system"}
COL = {"E1_rules": "#6c757d", "E2_single_llm": "#e07a5f", "E3_agents_no_verifier": "#3d85c6", "E4_full": "#2a9d8f"}

es = pd.read_csv(KEYS / "eval_set_draft.csv", dtype=str, encoding="utf-8-sig").set_index("eval_id")
gold = pd.read_csv(KEYS / "final_labels_real.csv", dtype=str, encoding="utf-8-sig").set_index("eval_id")
preds = pd.read_csv(RUN / "predictions.csv", dtype=str)
preds = preds[preds["run_id"].fillna("0") == preds["run_id"].fillna("0").iloc[0]]
lab = preds.pivot(index="claim_id", columns="system", values="label").apply(lambda c: c.map(NORM))
lab = lab.loc[gold.index]
lab["gold"] = gold["label"]
lab = lab.join(es[["plan_id", "state", "claim_type", "rule_type", "statement"]]).join(gold[["basis", "n_labellers"]])
lab["district"] = lab["plan_id"].str.split("/").str[-1]

# ---- E4 verdict details (rule check text of the last round) ----
vr = collections.defaultdict(list)
for l in (RUN / "E4/eval/verdicts_agents.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip():
        v = json.loads(l)
        vr[v["eval_id"]].append(v)
why, ver, rule_final = {}, {}, {}
for eid, g in vr.items():
    last = g[-1]
    rc = last.get("rule_checks") or []
    why[eid] = rc[-1]["why"] if rc else ""
    ver[eid] = last.get("verifier")
    rule_final[eid] = rc[-1]["rules"] if rc else last["label"]
lab["why"] = pd.Series(why)
lab["verifier"] = pd.Series(ver)


def pct_gap(w):
    m = re.search(r"is ([\d.]+)% from", w)
    return float(m.group(1)) if m else None


def cause(r):
    """One cause per wrong verdict (E4 full system). Order matters: first match wins."""
    w, ct, g, p = r["why"], r["claim_type"], r["gold"], r["E4_full"]
    if r["verifier"] == "disputed":
        return "Judge/rule disagreement (disputed)"
    if "no evidence that" in w and "is grown" in w:
        return "Data gap: crop not in district data"
    if "is not in the top_crops ranking" in w or "has no value" in w or "no recent" in w or "no top_crops" in w:
        return "Data gap: no value"
    if ct == "sowing_window" and p == "not_enough_evidence" and "7 or fewer" in w:
        return "Threshold edge: sowing slack (1-7 days outside window)"
    if ct == "sowing_window" and p == "contradicted" and "more than 7" in w:
        m = re.search(r"is (\d+) days outside", w)
        return "Threshold edge: sowing 8-14 days outside" if m and int(m.group(1)) <= 14 else "Rule too strict: sowing window far off"
    if ct == "sowing_window" and p == "supported" and g == "not_enough_evidence":
        return "Gold says not enough evidence (window text)"
    if ct == "monsoon_onset" and g == "not_enough_evidence":
        return "Onset text vague (gold: not enough evidence)"
    if ct == "monsoon_onset" and g == "contradicted":
        return "Onset text: plan week passes rule, labellers say wrong"
    if ct == "rainfall_normal" and p == "supported" and g == "contradicted":
        return "Rainfall: within 20% tolerance, labellers say wrong"
    if ct == "rainfall_normal" and p == "contradicted" and g == "supported":
        gp = pct_gap(w)
        return "Threshold edge: rainfall 20-30% from mean" if gp and gp < 30 else "Rainfall: >30% from mean, labellers say supported"
    if ct == "rainfall_normal" and g == "not_enough_evidence":
        return "Gold says not enough evidence (rainfall)"
    if ct == "crop_area" and "(6-10)" in w:
        return "Threshold edge: crop rank 6-10"
    if ct == "crop_area" and p == "contradicted" and ("below 10th" in w or "fall of 50%" in w):
        return "Crop data differs from plan figure (rank/fall rule)"
    if ct == "crop_area" and p == "supported" and g == "contradicted":
        return "Crop rank passes, plan area figure wrong"
    if ct == "contingency_crop_change" and p == "not_enough_evidence":
        return "Rule scope: drift test not above 0 / crop shift"
    if ct == "contingency_crop_change":
        return "Contingency: rule passes, labellers disagree"
    return "Other"


bad = lab[lab["E4_full"] != lab["gold"]].copy()
bad["cause"] = bad.apply(cause, axis=1)
bad["error_kind"] = np.where(bad["E4_full"] == "not_enough_evidence", "abstained (gold had answer)",
                      np.where(bad["gold"] == "not_enough_evidence", "answered (gold: not enough evidence)", "wrong label"))
bad[["plan_id", "claim_type", "gold", "E1_rules", "E2_single_llm", "E3_agents_no_verifier", "E4_full", "verifier",
     "cause", "error_kind", "basis", "why", "statement"]].to_csv(ERR / "e4_wrong_verdicts.csv")
pd.crosstab(bad["cause"], bad["claim_type"], margins=True).to_csv(ERR / "e4_causes_by_claim_type.csv")
cs = bad.groupby("cause").size().sort_values(ascending=False).rename("n").to_frame()
cs["share_of_wrong"] = (cs["n"] / len(bad)).round(3)
cs.to_csv(ERR / "e4_cause_summary.csv")

# where the LLM changes the answer (E4 vs rules only)
chg = lab[lab["E4_full"] != lab["E1_rules"]][["claim_type", "gold", "E1_rules", "E4_full", "verifier"]]
chg.to_csv(ERR / "e4_vs_rules_differences.csv")

# wrong confident verdicts (answered supported/contradicted but wrong) per system, by claim type
rows = []
for s in SYS:
    w = lab[(lab[s] != "not_enough_evidence") & (lab[s] != lab["gold"])]
    ab = lab[(lab[s] == "not_enough_evidence") & (lab["gold"] != "not_enough_evidence")]
    rows.append({"system": s, "wrong_confident": len(w), "abstained_gold_had_answer": len(ab),
                 "answered_gold_nee": int(((lab[s] != "not_enough_evidence") & (lab["gold"] == "not_enough_evidence")).sum())})
pd.DataFrame(rows).to_csv(ERR / "errors_by_system.csv", index=False)

# ---- tables: per system, per claim type, per state, per district ----
def macro_f1(g, p):
    f = []
    for c in sorted(set(g)):
        tp = ((g == c) & (p == c)).sum(); fp = ((g != c) & (p == c)).sum(); fn = ((g == c) & (p != c)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))


def table(by):
    out = []
    for key, g in lab.groupby(by):
        r = {by: key, "n": len(g)}
        for s in SYS:
            r[f"{NAMES[s]} acc"] = round(float((g[s] == g["gold"]).mean()), 3)
        out.append(r)
    return pd.DataFrame(out)


table("claim_type").to_csv(TAB / "accuracy_by_claim_type.csv", index=False)
table("state").to_csv(TAB / "accuracy_by_state.csv", index=False)
dist = table("district")
dist.insert(1, "state", dist["district"].map(lab.drop_duplicates("district").set_index("district")["state"]))
dist.sort_values(["state", "district"]).to_csv(TAB / "accuracy_by_district.csv", index=False)
summ = pd.read_csv(RES / "real_summary_all_keys.csv")
summ.to_csv(TAB / "per_system_all_keys.csv", index=False)
mc = lab.groupby("claim_type").apply(lambda g: pd.Series({f"{NAMES[s]} macroF1": round(macro_f1(g["gold"].to_numpy(), g[s].to_numpy()), 3) for s in SYS}))
mc.to_csv(TAB / "macro_f1_by_claim_type.csv")

# ---- charts ----
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(CH / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(CH / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def ci(s):
    a, b = s.strip("[]").split(",")
    return float(a), float(b)


# 1 real200 macro-F1 + CI
r = summ[summ["key"] == "real200"].set_index("system").loc[SYS]
fig, ax = plt.subplots(figsize=(6, 3.4))
v = r["macro_f1"].to_numpy(); lo, hi = zip(*[ci(x) for x in r["macro_f1_ci"]])
ax.bar([NAMES[s] for s in SYS], v, color=[COL[s] for s in SYS], yerr=[v - np.array(lo), np.array(hi) - v], capsize=4)
for i, x in enumerate(v):
    ax.text(i, 0.02, f"{x:.2f}", ha="center", color="white", fontweight="bold")
ax.set_ylabel("Macro-F1 (95% CI)"); ax.set_title("Real claims (n=200): final labels"); ax.set_ylim(0, 0.7)
plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
save(fig, "fig1_real200_macro_f1")

# 2 all keys grouped
ks = ["real200", "gold56", "agreed22", "P1_128", "P2_128"]
fig, ax = plt.subplots(figsize=(7.5, 3.6)); w = 0.2
for j, s in enumerate(SYS):
    vals = [summ[(summ["key"] == k) & (summ["system"] == s)]["macro_f1"].iloc[0] for k in ks]
    ax.bar(np.arange(len(ks)) + (j - 1.5) * w, vals, w, label=NAMES[s], color=COL[s])
ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"{k}\n(n={int(summ[summ['key']==k]['n_claims'].iloc[0])})" for k in ks])
ax.set_ylabel("Macro-F1"); ax.set_title("Macro-F1 on each answer key"); ax.legend(frameon=False, fontsize=8, ncol=2)
save(fig, "fig2_macro_f1_all_keys")

# 3 planted catch rate, with code-final
pc = pd.read_csv(RES / "planted_catch_with_code_final.csv").set_index("system")
order = ["E1_rules", "E2_single_llm", "E3_agents_no_verifier", "E4_full", "E4_code_final"]
labs = [NAMES.get(s, "Full system,\ncode check final") for s in order]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
v = pc.loc[order, "catch_rate"].to_numpy(); lo = pc.loc[order, "ci_lo"].to_numpy(); hi = pc.loc[order, "ci_hi"].to_numpy()
ax.bar(labs, v * 100, color=[COL.get(s, "#264653") for s in order], yerr=[(v - lo) * 100, (hi - v) * 100], capsize=4)
for i, x in enumerate(v):
    ax.text(i, 3, f"{int(round(x*100))}", ha="center", color="white", fontweight="bold")
ax.set_ylabel("Planted errors caught, of 100 (95% CI)"); ax.set_ylim(0, 105); ax.set_title("Planted errors (qwen3:14b run)")
plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
save(fig, "fig3_planted_catch")

# 4 planted by type
bt = pd.read_csv(RES / "planted_catch_by_type_with_code_final.csv")
piv = bt.pivot(index="error_type", columns="system", values="caught")
n = bt.groupby("error_type")["n"].first()
fig, ax = plt.subplots(figsize=(7.5, 3.6)); w = 0.16
for j, s in enumerate(order):
    ax.bar(np.arange(len(piv)) + (j - 2) * w, piv.loc[:, s] / n.loc[piv.index] * 100, w, label=NAMES.get(s, "Full, code final"), color=COL.get(s, "#264653"))
ax.set_xticks(range(len(piv))); ax.set_xticklabels(piv.index, rotation=10)
ax.set_ylabel("% caught (25 per type)"); ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower left"); ax.set_title("Planted errors by type")
save(fig, "fig4_planted_by_type")

# 5 error causes
fig, ax = plt.subplots(figsize=(7.5, 4.6))
c = cs.sort_values("n")
ax.barh(c.index, c["n"], color="#2a9d8f")
for i, x in enumerate(c["n"]):
    ax.text(x + 0.2, i, str(x), va="center", fontsize=8)
ax.set_xlabel(f"Wrong full-system verdicts (total {len(bad)})"); ax.set_title("Why the full system is wrong on real claims")
ax.tick_params(axis="y", labelsize=7.5)
save(fig, "fig5_error_causes")

# 6 per-district accuracy (E4 vs rules)
dd = dist.sort_values(["state", "district"])
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(np.arange(len(dd)) - 0.2, dd[f"{NAMES['E1_rules']} acc"], 0.4, color=COL["E1_rules"], label="Rules only")
ax.bar(np.arange(len(dd)) + 0.2, dd[f"{NAMES['E4_full']} acc"], 0.4, color=COL["E4_full"], label="Full system")
ax.set_xticks(range(len(dd))); ax.set_xticklabels(dd["district"], rotation=75, ha="right", fontsize=6.5)
ax.set_ylabel("Accuracy"); ax.set_title("Accuracy per district (real claims, small n per district)"); ax.legend(frameon=False)
save(fig, "fig6_per_district")

print("wrong E4 verdicts:", len(bad))
print(cs.to_string())
print(pd.DataFrame(rows).to_string(index=False))
print("E4 differs from rules on", len(chg), "claims")
print(chg.groupby(["claim_type", "verifier"]).size())
print(pd.read_csv(TAB / "accuracy_by_claim_type.csv").to_string(index=False))
print(pd.read_csv(TAB / "accuracy_by_state.csv").to_string(index=False))
print("districts:", len(dist), "n per district min/median/max:", dist["n"].min(), dist["n"].median(), dist["n"].max())
