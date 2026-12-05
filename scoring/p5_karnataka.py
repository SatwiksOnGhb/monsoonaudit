"""P5 step 4: score the three Karnataka runs (no LLM, reads verdict files only).

From the repo root:
    python scoring/p5_karnataka.py [--normal runs/ka_normal] [--planted runs/ka_planted]
                                         [--noverifier runs/ka_noverifier] [--out results/karnataka]

1. Planted errors: a claim in claims_planted/<code>.jsonl that differs from its claims/<code>.jsonl twin is a planted
   error (expected label: contradicted). Catch rate by error type, as the run wrote it and with the code rule check
   final on "disputed" verdicts, with exact (Clopper-Pearson) CIs.
2. Verifier effect: normal run (with verifier) vs no-verifier run on the same real claims: how many labels differ,
   not-enough-evidence share, disputed count, rounds, time; plus accuracy on the Karnataka claims that have a P3
   human label (exact McNemar).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from p4_eval.metrics import clopper_pearson  # noqa: E402
from p4_eval.stats import mcnemar_exact  # noqa: E402

CLAIMS, PLANTED_CLAIMS = Path("data/processed/claims"), Path("data/processed/claims_planted")
KEYS = Path("data/p3_keys")
IGNORE = {"statement", "quote_parts", "quote_match"}
TYPE_OF = {"rainfall_normal": "rainfall figure", "monsoon_onset": "onset week", "sowing_window": "sowing window",
           "crop_area": "crop (not grown)", "contingency_crop_change": "crop (not grown)"}


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def verdicts(root: Path, name: str) -> dict:
    out = {}
    for f in sorted(Path(root).glob(f"karnataka/*/{name}")):
        for v in read(f):
            if v.get("verifier") != "error":
                out[v["claim_id"]] = v
    return out


def code_final(v) -> str:
    rc = v.get("rule_checks") or []
    if v.get("verifier") == "disputed" and rc and rc[-1].get("rules"):
        return rc[-1]["rules"]
    return v["label"]


def planted_claims(codes) -> pd.DataFrame:
    rows = []
    for c in codes:
        a = {r["claim_id"]: r for r in read(CLAIMS / f"{c}.jsonl")}
        for p in read(PLANTED_CLAIMS / f"{c}.jsonl"):
            r = a.get(p["claim_id"])
            if r and (any(r.get(k) != p.get(k) for k in r if k not in IGNORE) or r["statement"] != p["statement"]):
                rows.append({"claim_id": p["claim_id"], "code": c, "district": p.get("district"), "claim_type": p["claim_type"],
                             "error_type": TYPE_OF.get(p["claim_type"], p["claim_type"]), "plan_statement": r["statement"],
                             "planted_statement": p["statement"]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--normal", default="runs/ka_normal")
    ap.add_argument("--planted", default="runs/ka_planted")
    ap.add_argument("--noverifier", default="runs/ka_noverifier")
    ap.add_argument("--out", default="results/karnataka")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    vn = verdicts(a.normal, "verdicts_agents.jsonl")
    vp = verdicts(a.planted, "verdicts_agents_planted.jsonl")
    vv = verdicts(a.noverifier, "verdicts_agents_noverifier.jsonl")
    codes = sorted({int(Path(f).parent.name) for f in Path(a.planted).glob("karnataka/*/verdicts_agents_planted.jsonl")})
    print(f"verdicts: normal {len(vn)}, planted {len(vp)}, no-verifier {len(vv)}; planted districts {len(codes)}")

    # ---- 1. planted errors ----
    if vp:
        pl = planted_claims(codes)
        # A claim naming several crops has one verdict per crop (ids end in "~Crop"). Roll them up to the claim, same rule as the
        # 300-claim evaluation: contradicted if any verdict is, supported if all are, else not_enough_evidence.
        by_claim: dict[str, list] = {}
        for vid, v in vp.items():
            by_claim.setdefault(vid.split("~")[0], []).append(v)

        def roll(vs, label_of):
            labs = [label_of(v) for v in vs]
            return "contradicted" if "contradicted" in labs else ("supported" if all(x == "supported" for x in labs) else "not_enough_evidence")

        pl["label_run"] = pl["claim_id"].map(lambda c: roll(by_claim[c], lambda v: v["label"]) if c in by_claim else None)
        pl["label_code_final"] = pl["claim_id"].map(lambda c: roll(by_claim[c], code_final) if c in by_claim else None)
        pl["verifier"] = pl["claim_id"].map(lambda c: ("disputed" if any(v.get("verifier") == "disputed" for v in by_claim[c])
                                                       else by_claim[c][0].get("verifier")) if c in by_claim else None)
        pl["n_crop_verdicts"] = pl["claim_id"].map(lambda c: len(by_claim.get(c, [])))
        miss = pl["label_run"].isna().sum()
        pl = pl[pl["label_run"].notna()].copy()
        pl["caught_run"] = pl["label_run"] == "contradicted"
        pl["caught_code_final"] = pl["label_code_final"] == "contradicted"
        pl.to_csv(out / "planted_claims_scored.csv", index=False)

        def agg(g):
            n = len(g); k1, k2 = int(g["caught_run"].sum()), int(g["caught_code_final"].sum())
            lo1, hi1 = clopper_pearson(k1, n); lo2, hi2 = clopper_pearson(k2, n)
            return pd.Series({"n": n, "caught_run": k1, "rate_run": round(k1 / n, 3), "ci_run": f"[{lo1:.2f}, {hi1:.2f}]",
                              "caught_code_final": k2, "rate_code_final": round(k2 / n, 3), "ci_code_final": f"[{lo2:.2f}, {hi2:.2f}]",
                              "disputed": int((g["verifier"] == "disputed").sum())})
        bt = pl.groupby("error_type").apply(agg)
        bt.loc["ALL"] = agg(pl)
        bt.to_csv(out / "planted_catch_by_error_type.csv")
        pl.groupby("district").apply(agg).to_csv(out / "planted_catch_by_district.csv")
        bt.attrs["without_verdict"] = int(miss)
        (out / "planted_not_checked.txt").write_text(f"{miss} planted claims have no verdict\n")
        print(f"planted claims scored {len(pl)} ({miss} without a verdict)\n", bt.to_string())

        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        t = bt.drop(index="ALL"); x = np.arange(len(t))
        ax.bar(x - 0.2, t["rate_run"] * 100, 0.4, color="#2a9d8f", label="Full system as run")
        ax.bar(x + 0.2, t["rate_code_final"] * 100, 0.4, color="#264653", label="Code check final")
        ax.set_xticks(x); ax.set_xticklabels([f"{i}\n(n={int(n)})" for i, n in zip(t.index, t["n"])])
        ax.set_ylabel("% planted errors caught"); ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=8, loc="lower left")
        ax.set_title("Karnataka planted errors by type"); ax.spines[["top", "right"]].set_visible(False)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"fig_karnataka_planted_by_type.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ---- 2. verifier effect ----
    if vn and vv:
        ids = sorted(set(vn) & set(vv))
        d = pd.DataFrame({"claim_id": ids, "with_verifier": [vn[c]["label"] for c in ids],
                          "no_verifier": [vv[c]["label"] for c in ids],
                          "verifier_status": [vn[c].get("verifier") for c in ids],
                          "rounds": [vn[c].get("rounds") for c in ids]})
        d["differs"] = d["with_verifier"] != d["no_verifier"]
        d.to_csv(out / "verifier_effect_claims.csv", index=False)
        pd.crosstab(d["no_verifier"], d["with_verifier"]).to_csv(out / "verifier_effect_crosstab.csv")
        rows = {"claims compared": len(d), "labels differ": int(d["differs"].sum()),
                "disputed (with verifier)": int((d["verifier_status"] == "disputed").sum()),
                "mean rounds (with verifier)": round(float(pd.to_numeric(d["rounds"]).mean()), 3),
                "not_enough_evidence share, with verifier": round(float((d["with_verifier"] == "not_enough_evidence").mean()), 3),
                "not_enough_evidence share, no verifier": round(float((d["no_verifier"] == "not_enough_evidence").mean()), 3),
                "total seconds, with verifier": round(sum(vn[c].get("seconds") or 0 for c in ids)),
                "total seconds, no verifier": round(sum(vv[c].get("seconds") or 0 for c in ids))}
        # accuracy on Karnataka claims with a P3 human label
        if (KEYS / "eval_set_draft.csv").exists() and (KEYS / "final_labels_real.csv").exists():
            es = pd.read_csv(KEYS / "eval_set_draft.csv", dtype=str, encoding="utf-8-sig")
            gk = pd.read_csv(KEYS / "final_labels_real.csv", dtype=str, encoding="utf-8-sig")[["eval_id", "label"]].merge(
                es[["eval_id", "claim_id", "state"]], on="eval_id")
            gk = gk[(gk["state"] == "Karnataka") & gk["claim_id"].isin(ids)].set_index("claim_id")
        else:
            print(f"note: no answer keys in {KEYS}; skipping accuracy on labelled Karnataka claims")
            gk = pd.DataFrame()
        if len(gk):
            g = gk["label"].to_numpy()
            pw = np.array([vn[c]["label"] for c in gk.index]); pn = np.array([vv[c]["label"] for c in gk.index])
            rows["labelled Karnataka claims"] = len(gk)
            rows["accuracy with verifier"] = round(float((pw == g).mean()), 3)
            rows["accuracy no verifier"] = round(float((pn == g).mean()), 3)
            m = mcnemar_exact(g, pw, pn)
            rows["McNemar p (with vs without verifier)"] = round(float(m["p"]), 4)
            rows["with right / no-verifier wrong"] = int(m["a_right_b_wrong"])
            rows["with wrong / no-verifier right"] = int(m["a_wrong_b_right"])
        pd.Series(rows, name="value").to_frame().to_csv(out / "verifier_effect_summary.csv")
        print(pd.Series(rows).to_string())
    else:
        print("verifier effect: need both normal and no-verifier verdicts")


if __name__ == "__main__":
    main()
