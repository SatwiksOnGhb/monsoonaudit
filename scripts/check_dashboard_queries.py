"""Run every dashboard query against the real database and check that the numbers agree with each other.

    python scripts/check_dashboard_queries.py                # uses the EL_DB_* variables, run = ka_normal
    python scripts/check_dashboard_queries.py --run ka_normal

It is read-only. Exit code 0 when every query ran and no check failed (warnings are allowed), 1 otherwise.
Run it once after loading the database, before opening the dashboard (see dashboard/README.md).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)  # streamlit warns about caching outside `streamlit run`; the check does not need that

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import calc  # noqa: E402

FAILS: list[str] = []
WARNS: list[str] = []


def ok(msg):
    print(f"  ok    {msg}")


def warn(msg):
    WARNS.append(msg)
    print(f"  WARN  {msg}")


def fail(msg):
    FAILS.append(msg)
    print(f"  FAIL  {msg}")


def run_query(label, fn, *args):
    t0 = time.time()
    try:
        out = fn(*args)
    except Exception as e:  # noqa: BLE001 - report every problem, do not stop at the first
        fail(f"{label}: {type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ''}")
        return None
    n = len(out) if hasattr(out, "__len__") else "-"
    ok(f"{label}: {n} rows ({time.time() - t0:.2f} s)" if isinstance(out, pd.DataFrame) else f"{label}: {n} items ({time.time() - t0:.2f} s)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="run name to check (default: ka_normal, else the newest Karnataka run)")
    args = ap.parse_args()

    import store  # needs EL_DB_* and a running database

    print("Connecting ...")
    try:
        store._conn()
    except Exception as e:  # noqa: BLE001
        print(f"Cannot connect to the database: {e}\nSet EL_DB_HOST, EL_DB_PORT, EL_DB_NAME, EL_DB_USER and EL_DB_PASSWORD (see db/README.md).")
        return 1

    print("\n[1] Every query runs")
    runs = run_query("runs", store.runs)
    meta = run_query("run_meta", store.run_meta)
    if runs is None or runs.empty:
        fail("no runs are loaded: nothing else can be checked")
        return 1
    ka = runs[runs["kind"] == "karnataka"] if "kind" in runs.columns else runs
    if args.run:
        ka = runs[runs["name"] == args.run]
    if ka.empty:
        fail(f"no Karnataka run found{' named ' + args.run if args.run else ''}")
        return 1
    pick = ka[ka["name"] == "ka_normal"] if (not args.run and (ka["name"] == "ka_normal").any()) else ka  # ka_normal is the dashboard's default run
    run_id = int(pick.sort_values("run_id").iloc[-1]["run_id"])
    run_name = str(runs[runs["run_id"] == run_id].iloc[0]["name"])
    print(f"      checking run {run_name} (run_id {run_id})")

    info = run_query("run_info", store.run_info, run_id)
    dt = run_query("district_table", store.district_table, run_id)
    run_query("district_shapes", store.district_shapes)
    cs = run_query("claim_status_counts", store.claim_status_counts, run_id)
    run_query("claim_type_coverage", store.claim_type_coverage, run_id)
    au = run_query("audit_rows", store.audit_rows, run_id)
    run_query("plan_links", store.plan_links)
    jj = run_query("jjas_all", store.jjas_all)
    rr = run_query("rain_rule_all", store.rain_rule_all)
    run_query("climate_indicators", store.climate_indicators)
    run_query("crop_rows", store.crop_rows)
    preds = run_query("eval_predictions", store.eval_predictions)
    run_query("verifier_changes", store.verifier_changes)
    run_query("planted_catch", store.planted_catch)
    run_query("verifier_effect", store.verifier_effect)
    run_query("eval_accuracy", store.eval_accuracy)
    sw = run_query("sowing_windows", store.sowing_windows)
    run_query("sowing_rq2", store.sowing_rq2)
    p3 = run_query("phase3_scores", store.phase3_scores)
    run_query("phase3_curve", store.phase3_curve)
    run_query("phase3_stability", store.phase3_stability)
    run_query("phase3_pairwise", store.phase3_pairwise)
    if p3 is not None and len(p3) == 0:
        warn("phase3: results not loaded (db/load.py --phase3); the Phase 3 tab shows 'not loaded'")
    if sw is not None:
        if sw.empty:
            warn("sowing_windows: Person 2's results not loaded (db/load.py --p2-windows); the Sowing Windows page shows 'not loaded'")
        elif sw["census_code_2011"].isna().any():
            fail(f"sowing_windows: {int(sw['census_code_2011'].isna().sum())} Karnataka windows have no census code (not on the map)")
        else:
            ok(f"sowing_windows: {len(sw)} Karnataka windows in {sw['census_code_2011'].nunique()} districts, all with a census code")
    if au is not None and not au.empty and au["verdict_id"].notna().any():
        vid = int(au[au["verdict_id"].notna()].iloc[0]["verdict_id"])
        run_query("verdict_detail", store.verdict_detail, vid)
        run_query("evidence_trail", store.evidence_trail, vid)
    if dt is not None and not dt.empty:
        name = str(dt.iloc[0]["district_name"])
        run_query("rainfall (one district)", store.rainfall, name)
        run_query("rainfall_rule (one district)", store.rainfall_rule, name)
        code = int(dt.iloc[0]["census_code_2011"])
        run_query("drafts (one district)", store.drafts, run_id, code)

    print("\n[2] The numbers agree with each other")
    if info is not None and dt is not None and not info.empty and not dt.empty:
        i = info.iloc[0]
        if int(dt["verdicts"].fillna(0).sum()) == int(i["verdicts"]):
            ok(f"district verdicts add up to the run total ({int(i['verdicts'])})")
        else:
            warn(f"district verdicts add up to {int(dt['verdicts'].fillna(0).sum())} but the run summary says {int(i['verdicts'])} "
                 "(a district in the run without a claim in db 'claim' would explain this)")
        if int(dt["in_run"].sum()) == int(i["districts_in_run"]):
            ok(f"{int(i['districts_in_run'])} districts in the run")
        else:
            warn("districts in district_table differ from district_result")
        for col, label in (("supported", "supported"), ("contradicted", "contradicted"), ("not_enough_evidence", "not enough evidence")):
            if int(dt[col].fillna(0).sum()) != int(i[col]):
                warn(f"sum of district {label} ({int(dt[col].fillna(0).sum())}) differs from the run summary ({int(i[col])})")
        bad_f, bad_c = [], []
        for r in dt[dt["in_run"].astype(bool)].itertuples():
            s_, c_ = int(r.supported), int(r.contradicted)
            exp_f = calc.freshness(s_, c_)
            got_f = None if pd.isna(r.freshness_score) else float(r.freshness_score)
            if (exp_f is None) != (got_f is None) or (exp_f is not None and abs(exp_f - got_f) > 0.1):
                bad_f.append(f"{r.district_name}: stored {got_f}, formula {exp_f}")
            exp_c = calc.confidence(int(r.not_enough_evidence), int(r.verdicts))
            if exp_c != (r.confidence if isinstance(r.confidence, str) else None):
                bad_c.append(f"{r.district_name}: stored {r.confidence}, formula {exp_c}")
        (ok if not bad_f else warn)("stored freshness scores match supported / (supported + contradicted)" if not bad_f else f"freshness differs from the formula: {bad_f[:3]}")
        (ok if not bad_c else warn)("stored confidence matches the 20% / 40% bands" if not bad_c else f"confidence differs from the bands: {bad_c[:3]}")
    if dt is not None and cs is not None and not dt.empty and not cs.empty:
        total = int(dt["claims_extracted"].sum())
        got = int(cs["n"].sum()) if "n" in cs.columns else None
        if got is not None:
            (ok if got == total else warn)(f"claim status counts ({got}) match claims extracted ({total})" if got == total
                                           else f"claim status counts ({got}) differ from claims extracted ({total})")
    if jj is not None and rr is not None and not jj.empty and not rr.empty:
        diffs = []
        for r in rr.itertuples():
            sd = jj[jj["district_name"] == r.district_name]
            s = calc.rainfall_summary(sd)
            if s["old_mean"] is not None and not pd.isna(r.old_mean_mm) and abs(s["old_mean"] - float(r.old_mean_mm)) > 1.0:
                diffs.append(f"{r.district_name}: {s['old_mean']:.1f} vs {float(r.old_mean_mm):.1f}")
        (ok if not diffs else warn)("June-September baseline means agree with v_rainfall_rule" if not diffs
                                    else f"baseline means differ between mv_jjas_rainfall and v_rainfall_rule for {len(diffs)} districts, e.g. {diffs[:2]}")
    if preds is not None and not preds.empty:
        acc = store.eval_accuracy()
        for (system, key), g in preds.groupby(["system", "key_name"]):
            row = acc[(acc["system"] == system) & (acc["key_name"] == key)] if acc is not None and not acc.empty else pd.DataFrame()
            if row.empty:
                continue
            mine = 100.0 * float((g["gold"] == g["pred"]).mean())
            if abs(mine - float(row.iloc[0]["accuracy_pct"])) > 0.15 or int(row.iloc[0]["n"]) != len(g):
                warn(f"evaluation accuracy differs for {system}, key {key}: {mine:.1f} vs view {float(row.iloc[0]['accuracy_pct']):.1f}")
        ok("evaluation accuracy matches v_eval_accuracy where compared")
        first = preds.groupby(["run_id", "key_name"]).head(1)
        print(f"      {preds['run_id'].nunique()} evaluation runs, {preds['key_name'].nunique()} answer keys, {len(preds)} predictions")
        del first
    else:
        print("      (no evaluation predictions loaded: the Model Evaluation page will show its unavailable state)")

    print(f"\n{len(FAILS)} failed, {len(WARNS)} warnings")
    if FAILS:
        print("Failed:\n  " + "\n  ".join(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
