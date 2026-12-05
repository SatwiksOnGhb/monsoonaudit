"""P5 check 1 (plan figures vs our data) and check 3 (placebo), Karnataka.

    python scoring/p5_checks.py --data data --out results/karnataka_checks

The synopsis and work split name these checks but do not define them. Definitions used here (P4's reading, to confirm
with P5):

Check 1, plan figures. The plans state their own numbers: normal rainfall and rainy days per season, and crop areas
for a reference year. Do our data reproduce them? Rainfall: plan figure vs our 1981-2010 district mean for the same
season. Crop area: plan figure ('000 ha) vs the district crop statistics in the plan's reference year. A large gap is
either a wrong plan figure or data that differ from the plan's source. This checks the evidence data, not "outdated".

Check 3, placebo. If the "has it changed?" test (old vs recent, Mann-Whitney, Benjamini-Hochberg across the 29
districts, plus the size rule of decision rules v2) were run on years assigned at random, it should flag almost no
district. We shuffle the 45 years (1981-2025) into a fake old group (30 years) and a fake recent group (15 years),
repeat many times, and compare with the real split (1981-2010 vs 2011-2025).
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents import standin_tools as st  # noqa: E402

OLD, RECENT = range(1981, 2011), range(2011, 2026)
N_PERM = 500
SEED = 20261206


def claims_karnataka(claims_dir):
    out = []
    for f in sorted(glob.glob(str(Path(claims_dir) / "*.jsonl"))):
        for l in Path(f).read_text(encoding="utf-8").splitlines():
            if l.strip():
                c = json.loads(l)
                if c.get("state") == "Karnataka":
                    out.append(c)
    return out


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    run = 1.0
    for rank, i in zip(range(n, 0, -1), order[::-1]):
        run = min(run, p[i] * n / rank)
        adj[i] = run
    return adj


# ---------------------------------------------------------------- check 1
def check1(claims):
    rows = []
    tab_cache = {}
    for c in claims:
        code = int(c["census_code_2011"])
        if c["rule_type"] == "rainfall_normal":
            m = f"{c['season']}_rainfall" if c["metric"] == "rainfall_mm" else f"{c['season']}_rainy_days"
            per = st._yearly(code, m, OLD)
            if len(per) < 10:
                continue
            ours, plan = statistics.mean(per.values()), float(c["value"])
            rows.append({"claim_id": c["claim_id"], "kind": "rainfall" if c["metric"] == "rainfall_mm" else "rainy days",
                         "season": c["season"], "district": c["district"], "plan": plan, "ours": round(ours, 1),
                         "abs_pct_diff": round(100 * abs(plan - ours) / ours, 1) if ours else None})
        elif c["rule_type"] == "normal_crop" and c["claim_type"] == "crop_area" and c.get("rule_crops") and c.get("ref_year"):
            try:
                year = int(str(c["ref_year"])[:4])
            except ValueError:
                continue
            if code not in tab_cache:
                tab_cache[code] = st._crop_table(code, None)
            area = tab_cache[code].get(year, {}).get(c["rule_crops"][0])
            if area is None or area <= 0:
                continue
            plan = float(c["value"]) * 1000
            rows.append({"claim_id": c["claim_id"], "kind": "crop area", "season": "", "district": c["district"],
                         "plan": plan, "ours": round(area, 1), "abs_pct_diff": round(100 * abs(plan - area) / area, 1)})
    d = pd.DataFrame(rows)
    summ = []
    for kind, g in d.groupby("kind"):
        x = g["abs_pct_diff"].dropna()
        summ.append({"kind": kind, "n": len(x), "median_abs_pct_diff": round(float(x.median()), 1),
                     "within_10pct": round(float((x <= 10).mean()), 3), "within_20pct": round(float((x <= 20).mean()), 3),
                     "over_40pct": round(float((x > 40).mean()), 3)})
    return d, pd.DataFrame(summ)


# ---------------------------------------------------------------- check 3
def flags(series: dict, old_years, new_years, measure: str) -> int:
    """Districts flagged as changed: corrected p < 0.05 and (rainfall: >= 10 % change; onset: >= 7 days shift)."""
    codes, pv, eff = [], [], []
    for code, per in series.items():
        o = [per[y] for y in old_years if y in per]
        r = [per[y] for y in new_years if y in per]
        if len(o) < 10 or len(r) < 5:
            continue
        p = st.mann_whitney_p(o, r)
        if p is None:
            continue
        if measure == "onset_day":
            e = abs(statistics.median(r) - statistics.median(o)) >= 7
        else:
            e = abs(statistics.mean(r) - statistics.mean(o)) >= 0.10 * statistics.mean(o)
        codes.append(code); pv.append(p); eff.append(e)
    if not codes:
        return 0
    adj = bh(pv)
    return int(sum(a < 0.05 and e for a, e in zip(adj, eff)))


def check3(codes, n_perm=N_PERM):
    rng = random.Random(SEED)
    years = list(range(1981, 2026))
    out = []
    for label, measure in [("SW monsoon rainfall (Jun-Sep)", "sw_monsoon_rainfall"), ("annual rainfall", "annual_rainfall"),
                           ("monsoon onset", "onset_day")]:
        series = {c: st._yearly(c, measure, years) for c in codes}
        real = flags(series, OLD, RECENT, measure)
        counts = []
        for _ in range(n_perm):
            y = years[:]
            rng.shuffle(y)
            counts.append(flags(series, y[:30], y[30:], measure))
        counts = np.array(counts)
        out.append({"measure": label, "districts": len(codes), "real_split_flagged": real,
                    "placebo_mean_flagged": round(float(counts.mean()), 2),
                    "placebo_max_flagged": int(counts.max()),
                    "placebo_runs_with_any_flag_pct": round(100 * float((counts > 0).mean()), 1),
                    "placebo_runs_with_flags_ge_real_pct": round(100 * float((counts >= real).mean()), 1),
                    "permutations": n_perm})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/karnataka_checks")
    ap.add_argument("--perms", type=int, default=N_PERM)
    a = ap.parse_args(argv)
    st._CTX["dir"] = str(Path(a.data) / "p2_karnataka")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    claims = claims_karnataka(Path(a.data) / "processed" / "claims")
    d1, s1 = check1(claims)
    d1.to_csv(out / "check1_plan_figures_per_claim.csv", index=False)
    s1.to_csv(out / "check1_plan_figures_summary.csv", index=False)
    codes = sorted(c for c, n in st.code_to_name().items() if n in st._rain())
    s3 = check3(codes, a.perms)
    s3.to_csv(out / "check3_placebo_summary.csv", index=False)
    print("CHECK 1: plan figures vs our data (Karnataka)\n", s1.to_string(index=False), "\n")
    print("CHECK 3: placebo (random year splits) vs the real split\n", s3.to_string(index=False))


if __name__ == "__main__":
    main()
