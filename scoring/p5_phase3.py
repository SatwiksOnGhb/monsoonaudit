"""Score the Phase 3 runs on P1's 60 labelled Karnataka claims: versions A, B, C, D and confidence curves.

    python scoring/p5_phase3.py --phase3 ../person4_agents/runs/phase3 --normal ../person4_agents/runs/ka_normal \
        --gold ../p5_scoring/karnataka_labels_scored/final_labels.csv --out ../p5_scoring/phase3_results

Versions (all qwen3:14b, same claims and data):
  A  AI alone | B  AI + grounding check (Verifier, code rules off) | C  full system | D  code rules only (no AI)
Each AI version has one answer at temperature 0 (t0) and 3 repeat tries at temperature 0.7.
Confidence of a claim = share of the 3 tries that give the same label as t0 (1.0 = sure, 0 = guessing).
Curve: answer only claims whose t0 label is an answer (not "not enough evidence") and whose confidence >= tau;
coverage = answered / all claims, accuracy = correct / answered.
Writes: phase3_system_scores.csv, phase3_confidence_curve.csv, phase3_stability.csv, phase3_pairwise_mcnemar.csv,
phase3_claim_level.csv, fig_phase3_confidence_curves.(png|pdf), PHASE3_SUMMARY.txt.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4_eval.metrics import ABSTAIN, accuracy, clopper_pearson  # noqa: E402
from p4_eval.schemas import normalize_label  # noqa: E402
from p4_eval.stats import mcnemar_exact  # noqa: E402
from scoring.p5_karnataka_labels import claim_labels, score  # noqa: E402

TRIES = (1, 2, 3)
VERSIONS = {"A": "AI alone", "B": "AI + grounding check", "C": "AI + grounding + rules (full)"}
TAUS = (0.0, 1 / 3, 2 / 3, 1.0)


def norm(x) -> str:
    x = normalize_label(x)
    return ABSTAIN if x == "INSUFFICIENT" else x


def single_labels(run: Path) -> dict[str, str]:
    p = run / "preds.csv"
    return {} if not p.exists() else {r.claim_id: r.label for r in pd.read_csv(p, dtype=str).itertuples()}


def agent_labels(run: Path) -> dict[str, str]:
    return claim_labels(run)["full"] if run.exists() else {}


def load(phase3: Path, normal: Path):
    t0, tries = {}, {}
    t0["A"] = single_labels(phase3 / "A_t0")
    t0["B"] = agent_labels(phase3 / "B_t0")
    t0["C"] = claim_labels(normal)["full"]          # the normal Karnataka run = C at temperature 0
    tries["A"] = [single_labels(phase3 / f"A_{i}") for i in TRIES]
    tries["B"] = [agent_labels(phase3 / f"B_{i}") for i in TRIES]
    tries["C"] = [agent_labels(phase3 / f"C_{i}") for i in TRIES]
    rules = claim_labels(normal)["rules"]           # D
    return t0, tries, rules


def vote(labels: list[str | None]) -> str:
    c = Counter(l for l in labels if l).most_common()
    return c[0][0] if c and c[0][1] >= 2 and (len(c) == 1 or c[1][1] < c[0][1]) else "not_enough_evidence"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase3", default="../person4_agents/runs/phase3")
    ap.add_argument("--normal", default="../person4_agents/runs/ka_normal")
    ap.add_argument("--gold", default="../p5_scoring/karnataka_labels_scored/final_labels.csv")
    ap.add_argument("--out", default="../p5_scoring/phase3_results")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gold_all = pd.read_csv(a.gold, dtype=str)
    gold = gold_all[["item_id", "label"]]
    key = gold_all[["item_id", "claim_id", "rule_type"]]
    ids = list(gold_all["claim_id"])
    t0, tries, rules = load(Path(a.phase3), Path(a.normal))

    systems = {f"{v} t0: {VERSIONS[v]}": t0[v] for v in VERSIONS if t0[v]}
    systems["D: code rules only (no AI)"] = rules
    for v in VERSIONS:
        done = [t for t in tries[v] if t]
        for i, t in enumerate(tries[v], 1):
            if t:
                systems[f"{v} try {i} (temp 0.7)"] = t
        if len(done) == 3:
            systems[f"{v} vote of 3 tries"] = {c: vote([t.get(c) for t in done]) for c in ids}
    tab = score(gold, systems, key)
    tab.to_csv(out / "phase3_system_scores.csv", index=False)

    # claim-level table with confidence
    g = gold_all.rename(columns={"label": "gold"})[["item_id", "claim_id", "rule_type", "gold"]].copy()
    g["gold"] = g["gold"].map(norm)
    for v in VERSIONS:
        if not t0[v]:
            continue
        g[f"{v}_t0"] = g["claim_id"].map(lambda c: norm(t0[v].get(c, "not_enough_evidence")))
        if all(tries[v]):
            for i, t in enumerate(tries[v], 1):
                g[f"{v}_try{i}"] = g["claim_id"].map(lambda c: norm(t.get(c, "not_enough_evidence")))
            g[f"{v}_conf"] = sum((g[f"{v}_try{i}"] == g[f"{v}_t0"]).astype(float) for i in TRIES) / 3
    g["D"] = g["claim_id"].map(lambda c: norm(rules.get(c, "not_enough_evidence")))
    g.to_csv(out / "phase3_claim_level.csv", index=False)

    # confidence curves and stability
    curve, stab = [], []
    n = len(g)
    d_cov = float((g["D"] != ABSTAIN).mean())
    for v in VERSIONS:
        if f"{v}_conf" not in g:
            continue
        stab.append({"version": v, "claims": n,
                     "all_3_tries_identical": int(((g[f"{v}_try1"] == g[f"{v}_try2"]) & (g[f"{v}_try2"] == g[f"{v}_try3"])).sum()),
                     "t0_equals_all_tries": int((g[f"{v}_conf"] == 1).sum())})
        for tau in TAUS:
            ans = (g[f"{v}_t0"] != ABSTAIN) & (g[f"{v}_conf"] >= tau - 1e-9)
            k, m = int((g[f"{v}_t0"][ans] == g["gold"][ans]).sum()), int(ans.sum())
            lo, hi = clopper_pearson(k, m)
            curve.append({"version": v, "tau": round(tau, 2), "answered": m, "coverage": round(m / n, 3),
                          "correct": k, "answered_only_accuracy": round(k / m, 3) if m else None,
                          "ci": f"[{lo:.2f}, {hi:.2f}]" if m else "", "wrong_confident": m - k,
                          "answers_at_least_as_many_as_D": m / n >= d_cov - 1e-9})
    d_ans = g["D"] != ABSTAIN
    kd = int((g["D"][d_ans] == g["gold"][d_ans]).sum())
    curve.append({"version": "D", "tau": None, "answered": int(d_ans.sum()), "coverage": round(d_cov, 3), "correct": kd,
                  "answered_only_accuracy": round(kd / max(1, int(d_ans.sum())), 3),
                  "ci": "[%.2f, %.2f]" % clopper_pearson(kd, int(d_ans.sum())), "wrong_confident": int(d_ans.sum()) - kd,
                  "answers_at_least_as_many_as_D": True})
    cdf = pd.DataFrame(curve)
    cdf.to_csv(out / "phase3_confidence_curve.csv", index=False)
    pd.DataFrame(stab).to_csv(out / "phase3_stability.csv", index=False)

    # paired tests on t0 answers
    cols = [c for c in ("A_t0", "B_t0", "C_t0", "D") if c in g]
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append({"system_1": cols[i], "system_2": cols[j], **mcnemar_exact(g["gold"], g[cols[i]], g[cols[j]])})
    pd.DataFrame(pairs).to_csv(out / "phase3_pairwise_mcnemar.csv", index=False)

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"A": "#D55E00", "B": "#0072B2", "C": "#009E73", "D": "#444444"}
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for v in VERSIONS:
        s = cdf[(cdf["version"] == v) & cdf["answered_only_accuracy"].notna()]
        if len(s):
            ax.plot(s["coverage"], s["answered_only_accuracy"], "-o", color=colors[v], lw=2, ms=6,
                    label=f"{v}: {VERSIONS[v]}")
            for r in s.itertuples():
                ax.annotate(f"{r.tau:.2f}".rstrip("0").rstrip(".") if r.tau else "0", (r.coverage, r.answered_only_accuracy),
                            textcoords="offset points", xytext=(4, 5), fontsize=7, color=colors[v])
    dr = cdf[cdf["version"] == "D"].iloc[0]
    ax.plot([dr["coverage"]], [dr["answered_only_accuracy"]], "s", color=colors["D"], ms=9, label="D: code rules only (no AI)")
    ax.set_xlabel("Coverage: share of the 60 claims the tool answers")
    ax.set_ylabel("Accuracy when it answers")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Answer only when sure: accuracy against coverage (labels on points = confidence cut)", fontsize=9)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_phase3_confidence_curves.png", dpi=200)
    fig.savefig(out / "fig_phase3_confidence_curves.pdf")

    keep = ["system", "n_claims", "accuracy", "accuracy_ci", "answered", "coverage", "answered_only_accuracy",
            "answered_only_ci", "wrong_confident"]
    lines = ["PHASE 3 results on P1's 60 labelled Karnataka claims (qwen3:14b)", "",
             tab[keep].to_string(index=False), "", "Confidence curve (answer only if t0 answers and confidence >= tau):",
             cdf.drop(columns=["answers_at_least_as_many_as_D"]).to_string(index=False), "",
             "Stability (3 tries at temperature 0.7):", pd.DataFrame(stab).to_string(index=False), "",
             "Pairwise exact McNemar on t0 answers:", pd.DataFrame(pairs).to_string(index=False), "",
             "Gold labels: " + str(g["gold"].value_counts().to_dict())]
    (out / "PHASE3_SUMMARY.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
