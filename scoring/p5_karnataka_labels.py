"""Score the Karnataka runs against the hand-made labels (sheets from make_karnataka_label_sheets.py).

    python scoring/p5_karnataka_labels.py --key results/karnataka_labels/labelling_key_PRIVATE.csv \
        --labels labels_karnataka_P1.csv labels_karnataka_P5.csv [--adjudicated adjudicated.csv] \
        --normal runs/ka_normal --noverifier runs/ka_noverifier --out results/karnataka_labels_scored

Final label of an item: the one human label, or the agreed label of two, or P3's adjudicated label when the two differ
(items still disagreeing are listed in disagreements_for_P3.csv and left out of scoring). Labels marked ai_assisted
never count. Systems are compared at claim level; a claim with several crop verdicts rolls up as: contradicted if any
verdict is, supported if all are, else not enough evidence (same rule as the 300-claim evaluation).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4_eval.metrics import ABSTAIN, abstention_summary, accuracy, clopper_pearson, cohen_kappa, confusion, macro_f1  # noqa: E402
from p4_eval.schemas import normalize_label  # noqa: E402
from p4_eval.stats import mcnemar_exact  # noqa: E402


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def code_final(v) -> str:
    rc = v.get("rule_checks") or []
    if v.get("verifier") == "disputed" and rc and rc[-1].get("rules"):
        return rc[-1]["rules"]
    return v["label"]


def rule_label(v) -> str:
    rc = v.get("rule_checks") or []
    return rc[-1]["rules"] if rc and rc[-1].get("rules") else "not_enough_evidence"


def roll_up(labels) -> str:
    labels = list(labels)
    if "contradicted" in labels:
        return "contradicted"
    return "supported" if labels and all(x == "supported" for x in labels) else "not_enough_evidence"


def claim_labels(run_dir: Path) -> dict[str, dict[str, str]]:
    """{system: {claim_id: label}} for one run folder (verdicts rolled up per claim)."""
    by = {"full": {}, "code_final": {}, "rules": {}}
    groups: dict[str, list] = {}
    for f in sorted(Path(run_dir).glob("karnataka/*/verdicts_agents*.jsonl")):
        for v in read_jsonl(f):
            if v.get("verifier") == "error":
                continue
            groups.setdefault(v["claim_id"].split("~")[0], []).append(v)
    for cid, vs in groups.items():
        by["full"][cid] = roll_up(v["label"] for v in vs)
        by["code_final"][cid] = roll_up(code_final(v) for v in vs)
        by["rules"][cid] = roll_up(rule_label(v) for v in vs)
    return by


def load_labels(paths) -> pd.DataFrame:
    frames = []
    for p in paths:
        d = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
        d["file"] = Path(p).name
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[d["label"].str.strip() != ""].copy()
    d["label"] = d["label"].map(normalize_label)
    d["ai"] = d.get("labeller_type", "human").eq("ai_assisted")
    return d


def final_labels(labels: pd.DataFrame, adjudicated: pd.DataFrame | None):
    """-> (final per item, overlap table, disagreements)"""
    human = labels[~labels["ai"]]
    rows, overlap, dis = [], [], []
    for item, g in human.groupby("item_id"):
        g = g.drop_duplicates("labeller", keep="last")
        labs = list(g["label"])
        if len(labs) == 1:
            rows.append({"item_id": item, "label": labs[0], "basis": "single", "n_labellers": 1})
        else:
            a, b = labs[0], labs[1]
            overlap.append({"item_id": item, "a": a, "b": b})
            if a == b:
                rows.append({"item_id": item, "label": a, "basis": "agreed", "n_labellers": len(labs)})
            else:
                adj = None
                if adjudicated is not None and item in set(adjudicated["item_id"]):
                    adj = normalize_label(adjudicated.set_index("item_id").loc[item, "label"])
                if adj:
                    rows.append({"item_id": item, "label": adj, "basis": "adjudicated", "n_labellers": len(labs)})
                else:
                    dis.append({"item_id": item, **{f"label_{r.labeller}": r.label for r in g.itertuples()},
                                **{f"note_{r.labeller}": r.notes for r in g.itertuples()}})
    return pd.DataFrame(rows), pd.DataFrame(overlap), pd.DataFrame(dis)


def score(gold: pd.DataFrame, systems: dict[str, dict[str, str]], key: pd.DataFrame) -> pd.DataFrame:
    g = gold.merge(key[["item_id", "claim_id", "rule_type"]], on="item_id")
    out = []
    for name, lab in systems.items():
        s = g[g["claim_id"].isin(lab)].copy()
        pred = s["claim_id"].map(lambda c: normalize_label(lab[c])).map(lambda x: ABSTAIN if x == "INSUFFICIENT" else x)
        gold_l = s["label"].map(lambda x: ABSTAIN if x == "INSUFFICIENT" else x)
        n = len(s)
        ab = abstention_summary(gold_l, pred)
        ans = pred != ABSTAIN
        k_ans = int((pred[ans] == gold_l[ans]).sum())
        lo, hi = clopper_pearson(k_ans, int(ans.sum()))
        ka = int((pred == gold_l).sum())
        lo_a, hi_a = clopper_pearson(ka, n)
        out.append({"system": name, "n_claims": n, "accuracy": round(accuracy(gold_l, pred), 3),
                    "accuracy_ci": f"[{lo_a:.2f}, {hi_a:.2f}]", "macro_f1": round(macro_f1(gold_l, pred), 3),
                    "answered": int(ans.sum()), "coverage": round(ab["coverage"], 3),
                    "answered_correct": k_ans,
                    "answered_only_accuracy": round(k_ans / max(1, int(ans.sum())), 3),
                    "answered_only_ci": f"[{lo:.2f}, {hi:.2f}]", "wrong_confident": ab["wrong_confident"],
                    "abstained_but_gold_had_answer": ab["over_abstained"]})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--adjudicated")
    ap.add_argument("--normal", default="runs/ka_normal")
    ap.add_argument("--noverifier", default="runs/ka_noverifier")
    ap.add_argument("--out", default="results/karnataka_labels_scored")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(a.key, dtype=str)
    labels = load_labels(a.labels)
    adj = pd.read_csv(a.adjudicated, dtype=str, encoding="utf-8-sig") if a.adjudicated else None
    gold, overlap, dis = final_labels(labels, adj)
    gold.merge(key, on="item_id").to_csv(out / "final_labels.csv", index=False)
    if len(dis):
        dis.to_csv(out / "disagreements_for_P3.csv", index=False)
    lines = [f"Items labelled by a human: {labels[~labels['ai']]['item_id'].nunique()} of {len(key)}; "
             f"AI-assisted labels left out: {int(labels['ai'].sum())}; in final labels: {len(gold)}; "
             f"waiting for P3: {len(dis)}"]
    if len(overlap):
        agree = float((overlap["a"] == overlap["b"]).mean())
        lines.append(f"Both labellers on {len(overlap)} items: raw agreement {agree:.0%}, Cohen's kappa "
                     f"{cohen_kappa(overlap['a'], overlap['b']):.2f} (before adjudication)")
    nm = claim_labels(Path(a.normal))
    nv = claim_labels(Path(a.noverifier))
    systems = {"Full system (code check final)": nm["code_final"], "Full system (as the run wrote it)": nm["full"],
               "Code rules only": nm["rules"], "Agents without Verifier": nv["full"]}
    tab = score(gold, systems, key)
    tab.to_csv(out / "system_scores.csv", index=False)
    g = gold.merge(key[["item_id", "claim_id", "rule_type"]], on="item_id")
    g["gold"] = g["label"]
    for name, lab in systems.items():
        g[name] = g["claim_id"].map(lambda c: normalize_label(lab.get(c, "not_enough_evidence")))
    g.to_csv(out / "claim_level_predictions.csv", index=False)
    by_type = []
    for rt, s in g.groupby("rule_type"):
        for name in systems:
            ans = s[name] != "INSUFFICIENT"
            by_type.append({"rule_type": rt, "system": name, "n": len(s), "accuracy": round(float((s[name] == s["gold"]).mean()), 3),
                            "answered": int(ans.sum()),
                            "answered_only_accuracy": round(float((s[name][ans] == s["gold"][ans]).mean()), 3) if ans.any() else None})
    pd.DataFrame(by_type).to_csv(out / "scores_by_claim_type.csv", index=False)
    confusion(g["gold"], g[list(systems)[0]]).to_csv(out / "confusion_full_system.csv")
    pairs = []
    names = list(systems)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = mcnemar_exact(g["gold"], g[names[i]], g[names[j]])
            pairs.append({"A": names[i], "B": names[j], **r})
    pd.DataFrame(pairs).to_csv(out / "pairwise_mcnemar.csv", index=False)
    lines += ["", tab.to_string(index=False), "", "Gold labels: " + str(g["gold"].value_counts().to_dict())]
    (out / "SUMMARY.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
