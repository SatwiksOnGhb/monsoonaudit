"""A fake data layer for the dashboard tests: same functions as dashboard/store.py, small made-up tables, no database.

The numbers are invented for testing the page code only. They are never shown to users.
"""
from __future__ import annotations

import json
import types

import numpy as np
import pandas as pd

LABELS = ["supported", "contradicted", "not_enough_evidence"]


def square(x, y, s=0.8):
    return {"type": "Polygon", "coordinates": [[[x, y], [x + s, y], [x + s, y + s], [x, y + s], [x, y]]]}


def make_store(empty_results: bool = False, no_runs: bool = False, partial: bool = True, labels: bool = False, sowing: bool = True, phase3: bool = False):
    s = types.ModuleType("store")
    rng = np.random.default_rng(1)

    # ---------------------------------------------------------------- runs
    s.runs = lambda: pd.DataFrame({"run_id": [3, 2, 1] if not no_runs else [], "name": ["ka_noverifier", "ka_planted", "ka_normal"] if not no_runs else [],
                                   "system": ["agents"] * 3 if not no_runs else [], "planted": [False, True, False] if not no_runs else [],
                                   "verifier": [False, True, True] if not no_runs else [], "model": ["qwen3:14b"] * 3 if not no_runs else []})
    info = {"run_id": 1, "name": "ka_normal", "kind": "karnataka", "system": "agents", "planted": False, "verifier": True, "model": "qwen3:14b",
            "started_at": pd.Timestamp("2026-12-04 21:00"), "loaded_at": pd.Timestamp("2026-12-05 09:00"), "rules_hash": "abc1234567", "notes": None,
            "prompt_versions": json.dumps({"judge": "v3"}), "verdicts": 180, "supported": 30, "contradicted": 12, "not_enough_evidence": 138, "disputed": 4,
            "reused": 0, "mean_rounds": 1.2, "verdict_hours": 3.5, "llm_calls": 900, "input_tokens": 1_000_000, "output_tokens": 200_000,
            "districts_in_run": 2 if partial else 3, "claims_checked": 120}

    def run_info(run_id):
        d = dict(info)
        d["run_id"] = run_id
        return pd.DataFrame([d])
    s.run_info = run_info

    # ---------------------------------------------------------------- districts
    rows = [
        dict(census_code_2011=555, district_name="Belgaum", plan_id="KA-555", claims_extracted=300, claims_checkable=70, claims_nee_by_rule=10, claims_not_checkable=220,
             in_run=True, verdicts=100, supported=26, contradicted=6, not_enough_evidence=68, freshness_score=81.25, confidence="low", contradicted_pct=6.0,
             rainfall_change_pct=-8.0, claims_checked=66, disputed=2),
        dict(census_code_2011=556, district_name="Bagalkot", plan_id="KA-556", claims_extracted=250, claims_checkable=60, claims_nee_by_rule=8, claims_not_checkable=182,
             in_run=True, verdicts=80, supported=4, contradicted=6, not_enough_evidence=70, freshness_score=None, confidence="low", contradicted_pct=7.5,
             rainfall_change_pct=3.3, claims_checked=54, disputed=2),
        dict(census_code_2011=557, district_name="Gadag", plan_id="KA-557", claims_extracted=200, claims_checkable=50, claims_nee_by_rule=5, claims_not_checkable=145,
             in_run=not partial, verdicts=0, supported=0, contradicted=0, not_enough_evidence=0, freshness_score=None, confidence=None, contradicted_pct=None,
             rainfall_change_pct=-2.0, claims_checked=0, disputed=0),
    ]
    dt = pd.DataFrame(rows)
    if partial:
        for c in ("verdicts", "supported", "contradicted", "not_enough_evidence"):
            dt.loc[dt["census_code_2011"] == 557, c] = np.nan
    s.district_table = lambda run_id: dt.copy()
    s.district_shapes = lambda: {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": square(74.0, 15.5), "properties": {"district_name": "Belgaum", "census_code_2011": 555}},
        {"type": "Feature", "geometry": square(75.0, 16.0), "properties": {"district_name": "Bagalkot", "census_code_2011": 556}},
        {"type": "Feature", "geometry": square(75.5, 15.0), "properties": {"district_name": "Gadag", "census_code_2011": 557}}]}
    s.claim_status_counts = lambda run_id: pd.DataFrame({"check_status": ["checkable", "nee_by_rule", "not_checkable", "checkable"],
                                                         "in_run": [True, True, True, False], "n": [130, 18, 402, 50]})
    s.claim_type_coverage = lambda run_id: pd.DataFrame({"claim_type": ["rainfall_normal", "onset_normal", "contingency_crop_change"], "extracted": [100, 80, 370],
                                                         "checkable": [90, 40, 0], "nee_by_rule": [0, 8, 10], "not_checkable": [10, 32, 360], "with_verdict": [90, 48, 10]})

    # ---------------------------------------------------------------- claims, verdicts, evidence
    claims = []
    for code, n in ((555, 6), (556, 4), (557, 2)):
        for k in range(n):
            lab = LABELS[k % 3] if code != 557 else None
            claims.append(dict(
                claim_id=f"Karnataka/{code}#p{k + 1}#r{k}", census_code_2011=code, claim_district={555: "Belgaum", 556: "Bagalkot", 557: "Gadag"}[code], plan_id=f"KA-{code}",
                claim_type=["rainfall_normal", "onset_normal", "contingency_crop_change"][k % 3], rule_type=["rainfall_normal", "onset_normal", "sowing_window"][k % 3],
                statement=f"Statement {k} <b>bold & risky</b> for {code}", season="Kharif", crop=["Sunflower", "Cotton", None][k % 3], metric=None, value=560.6, page=k + 1,
                claim_check_status="checkable" if lab else "not_checkable", verdict_id=code * 10 + k if lab else np.nan, crop_variant="Sunflower" if k == 2 else "",
                label=lab, rule_label_final="contradicted" if lab == "supported" and k == 3 else lab, reason="plan_figure" if lab else None,
                verifier=("disputed" if k == 3 else "passed") if lab else None, verdict_check_status="checkable" if lab else None, rounds=2 if lab else np.nan,
                reused_from=None, seconds=12.0 if lab else np.nan, n_evidence=2 if lab else 0))
    audit = pd.DataFrame(claims)
    s.audit_rows = lambda run_id: audit.copy()

    rule_checks = json.dumps([{"round": 1, "judge": "supported", "rules": "contradicted", "why": "plan figure 30% off", "judge_reason": "close", "rule_reasons": ["x"]},
                              {"round": 2, "judge": "contradicted", "rules": "contradicted", "why": "agree"}])
    s.verdict_detail = lambda vid: pd.DataFrame({"verdict_id": [vid], "explanation": ["Plan figure is 30% off the recent mean [c1] & <script>alert(1)</script>."],
                                                 "cited_call_ids": [json.dumps(["c1"])], "judge_errors": [json.dumps(["bad json"])],
                                                 "rule_checks": [rule_checks], "prompt_versions": [json.dumps({"judge": "v3"})]})
    s.evidence_trail = lambda vid: pd.DataFrame({"call_id": ["c1", "c2"], "tool": ["compare_periods", "get_series"], "args": [json.dumps({"d": "x"}), "{}"],
                                                 "value": [json.dumps({"old": 600, "new": 550}), json.dumps([1, 2, 3])], "units": ["mm", None],
                                                 "years": [json.dumps([1981, 2025]), None], "source": ["IMD", None], "auto": [False, True]})
    s.evidence = lambda vid: s.evidence_trail(vid)
    s.plan_links = lambda: pd.DataFrame({"census_code_2011": [555, 556], "district": ["Belgaum", "Bagalkot"], "url": ["https://example.org/a.pdf", "https://example.org/b.pdf"]})
    s.drafts = lambda run_id, code: pd.DataFrame({"claim_id": ["a", "b"], "update_text": ["Revise this item.", None], "source": ["llm", None], "same_as": [None, "a"]})

    # ---------------------------------------------------------------- rainfall and crops
    years = list(range(1981, 2026))
    jj = pd.concat([pd.DataFrame({"district_name": n, "year": years, "jjas_mm": base + rng.normal(0, 60, len(years))})
                    for n, base in (("Belgaum", 700.0), ("Bagalkot", 450.0), ("Gadag", 400.0))], ignore_index=True)
    s.jjas_all = lambda: jj.copy()
    s.rainfall = lambda name: jj[jj["district_name"] == name][["year", "jjas_mm"]].reset_index(drop=True)
    rr = pd.DataFrame({"district_name": ["Belgaum", "Bagalkot", "Gadag"], "old_mean_mm": [700.0, 450.0, 400.0], "recent_mean_mm": [644.0, 465.0, 392.0],
                       "change_pct": [-8.0, 3.3, -2.0], "deficient_years": [1, 0, 1]})
    s.rain_rule_all = lambda: rr.copy()
    s.rainfall_rule = lambda name: rr[rr["district_name"] == name].drop(columns="district_name").reset_index(drop=True)
    ci_rows = []
    for n in ("Belgaum", "Bagalkot", "Gadag"):
        for y in years:
            ci_rows.append(dict(district_name=n, year=y, observation_days=365 if y != 2025 else 300, annual_rainfall_mm=900.0, wet_days=70 + int(rng.integers(0, 20)),
                                days_2_5mm=60, days_20mm=8, days_50mm=2, days_100mm=0, longest_dry_spell=40, longest_monsoon_dry_spell=14))
    s.climate_indicators = lambda: pd.DataFrame(ci_rows)
    crop = []
    for n in ("Belgaum", "Bagalkot"):
        for crop_name in ("Sunflower", "Cotton"):
            for y in range(1998, 2023):
                crop.append(dict(district_name=n, crop_year=f"{y}-{y + 1}", crop_name=crop_name, season="Kharif", area=1000.0 + 10 * (y - 1998), area_unit="Hectare",
                                 production=1500.0 + 5 * (y - 1998), production_unit="Tonnes", crop_yield=1.5, yield_unit="Tonnes per Hectare"))
    s.crop_rows = lambda: pd.DataFrame(crop)

    # ---------------------------------------------------------------- evaluation
    sy = ["E1_rules", "E2_single_llm", "E3_agents_no_verifier", "E4_full"]
    rm = pd.DataFrame({"run_id": [11, 12, 13, 14, 1, 2, 3],
                       "name": [f"eval_30sep_{x}" for x in sy] + ["ka_normal", "ka_planted", "ka_noverifier"],
                       "kind": ["eval"] * 4 + ["karnataka"] * 3, "system": sy + ["agents"] * 3, "planted": [False] * 4 + [False, True, False],
                       "verifier": [True, True, False, True, True, True, False], "model": ["m"] * 7, "started_at": [pd.NaT] * 7, "loaded_at": [pd.Timestamp("2026-12-05")] * 7,
                       "rules_hash": ["h" * 12] * 7, "notes": [None] * 7, "prompt_versions": [json.dumps({"judge": "v3"})] * 7, "verdicts": [0] * 4 + [180, 20, 180],
                       "supported": [0] * 7, "contradicted": [0] * 7, "not_enough_evidence": [0] * 7, "disputed": [0] * 7, "reused": [0] * 7, "mean_rounds": [1.0] * 7,
                       "verdict_hours": [0.0] * 7, "llm_calls": [0] * 7, "input_tokens": [0] * 7, "output_tokens": [0] * 7})
    s.run_meta = (lambda: rm.iloc[0:0]) if empty_results else (lambda: rm.copy())
    ev = []
    for si, name in enumerate(sy):
        for k, key_items in (("real200", 40), ("planted_100", 20)):
            for n in range(key_items):
                gold = LABELS[n % 3] if k == "real200" else "contradicted"
                pred = gold if (n + si) % 3 else LABELS[(n + si) % 3]
                ev.append(dict(run_id=11 + si, run_name=f"eval_30sep_{name}", system=name, key_name=k, eval_id=f"{k}-{n}", gold=gold, pred=pred, verifier="passed",
                               rule_label_final=pred, item_source="real" if k == "real200" else "planted", error_type=None if k == "real200" else ["onset week", "crop name"][n % 2],
                               claim_type="rainfall_normal"))
    s.eval_predictions = (lambda: pd.DataFrame(columns=["run_id", "run_name", "system", "key_name", "eval_id", "gold", "pred", "verifier", "rule_label_final",
                                                        "item_source", "error_type", "claim_type"])) if empty_results else (lambda: pd.DataFrame(ev))
    pc_rows = []
    for si, name in enumerate(sy):
        for et in ("onset week", "crop name"):
            pc_rows.append(dict(run_name=f"eval_30sep_{name}", source="p3_key", error_type=et, n=10, caught_as_run=5 + si, caught_code_final=5 + si, no_verdict=0))
    pc_rows.append(dict(run_name="ka_planted", source="diff", error_type="onset week", n=29, caught_as_run=26, caught_code_final=26, no_verdict=0))
    pcdf = pd.DataFrame(pc_rows)
    s.planted_catch = (lambda: pcdf.iloc[0:0]) if empty_results else (lambda: pcdf.copy())
    ve = pd.DataFrame({"claim_id": ["a", "b", "c"], "crop_variant": ["", "", ""], "census_code_2011": [555, 555, 555],
                       "label_with_verifier": ["contradicted", "supported", "not_enough_evidence"], "label_no_verifier": ["supported", "supported", None],
                       "differs": [True, False, True]})
    s.verifier_effect = (lambda: ve.iloc[0:0]) if empty_results else (lambda: ve.copy())
    s.verifier_changes = (lambda: pd.DataFrame(columns=["claim_id", "crop_variant", "census_code_2011", "label_with_verifier", "label_no_verifier", "claim_type", "statement", "page"])
                          ) if empty_results else (lambda: pd.DataFrame({"claim_id": ["a", "c"], "crop_variant": ["", ""], "census_code_2011": [555, 555],
                                                                         "label_with_verifier": ["contradicted", "not_enough_evidence"], "label_no_verifier": ["supported", None],
                                                                         "claim_type": ["rainfall_normal", "onset_normal"], "statement": ["S a", "S c"], "page": [1, 2]}))
    s.run_summary = lambda: rm.copy()
    s.eval_accuracy = lambda: pd.DataFrame(columns=["system", "key_name", "n", "correct", "accuracy_pct", "abstained", "wrong_confident"])
    s.district_map = lambda run_id: dt.copy()
    cols = ["system", "n_claims", "accuracy", "accuracy_lo", "accuracy_hi", "macro_f1", "answered", "coverage", "answered_correct",
            "answered_only_accuracy", "answered_only_lo", "answered_only_hi", "wrong_confident", "abstained_but_gold_had_answer"]
    kl = pd.DataFrame([["Full system (code check final)", 60, 0.78, 0.66, 0.88, 0.77, 23, 0.38, 20, 0.87, 0.66, 0.97, 3, 10],
                       ["Agents without Verifier", 60, 0.43, 0.31, 0.57, 0.43, 49, 0.82, 18, 0.37, 0.23, 0.52, 31, 3]], columns=cols)
    kli = pd.DataFrame({"label": ["supported"] * 15 + ["contradicted"] * 15 + ["not_enough_evidence"] * 30, "basis": ["single"] * 60,
                        "n_labellers": [1] * 60, "rule_type": ["crop_area"] * 60})
    klt = pd.DataFrame({"rule_type": ["crop_area"] * 2, "system": ["Full system (code check final)", "Agents without Verifier"], "n": [60, 60],
                        "accuracy": [0.78, 0.43], "answered": [23, 49], "answered_only_accuracy": [0.87, 0.37]})
    if labels:
        s.karnataka_label_scores, s.karnataka_label_items, s.karnataka_label_by_type = (lambda: kl.copy()), (lambda: kli.copy()), (lambda: klt.copy())
    else:
        s.karnataka_label_scores, s.karnataka_label_items, s.karnataka_label_by_type = (lambda: kl.iloc[0:0]), (lambda: kli.iloc[0:0]), (lambda: klt.iloc[0:0])

    # ---------------------------------------------------------------- Phase 3 (made up)
    p3c = ["system", "n_claims", "accuracy", "accuracy_lo", "accuracy_hi", "answered", "coverage", "answered_correct", "answered_only_accuracy",
           "answered_only_lo", "answered_only_hi", "wrong_confident"]
    p3 = pd.DataFrame([["A t0: AI alone", 60, 0.45, 0.32, 0.58, 59, 0.98, 27, 0.46, 0.33, 0.59, 32],
                       ["B t0: AI + grounding check", 60, 0.5, 0.37, 0.63, 52, 0.87, 30, 0.58, 0.43, 0.71, 22],
                       ["C t0: AI + grounding + rules (full)", 60, 0.58, 0.45, 0.71, 48, 0.8, 34, 0.71, 0.56, 0.83, 14],
                       ["D: code rules only (no AI)", 60, 0.58, 0.45, 0.71, 48, 0.8, 34, 0.71, 0.56, 0.83, 14],
                       ["A try 1 (temp 0.7)", 60, 0.43, 0.3, 0.56, 58, 0.97, 26, 0.45, 0.32, 0.58, 32]], columns=p3c)
    p3v = pd.DataFrame([["A", 0.0, 59, 0.98, 27, 0.46, 0.33, 0.59, 32], ["A", 1.0, 30, 0.5, 18, 0.6, 0.41, 0.77, 12],
                        ["B", 0.0, 52, 0.87, 30, 0.58, 0.43, 0.71, 22], ["B", 1.0, 35, 0.58, 24, 0.69, 0.51, 0.83, 11],
                        ["C", 0.0, 48, 0.8, 34, 0.71, 0.56, 0.83, 14], ["C", 1.0, 46, 0.77, 34, 0.74, 0.59, 0.86, 12],
                        ["D", None, 48, 0.8, 34, 0.71, 0.56, 0.83, 14]],
                       columns=["version", "tau", "answered", "coverage", "correct", "answered_only_accuracy", "answered_only_lo", "answered_only_hi", "wrong_confident"])
    p3s = pd.DataFrame({"version": ["A", "B", "C"], "claims": [60] * 3, "all_3_tries_identical": [30, 40, 55], "t0_equals_all_tries": [28, 38, 54]})
    p3p = pd.DataFrame({"system_1": ["A_t0", "B_t0"], "system_2": ["C_t0", "C_t0"], "a_right_b_wrong": [3, 1], "a_wrong_b_right": [12, 5], "p": [0.035, 0.22]})
    if phase3:
        s.phase3_scores, s.phase3_curve, s.phase3_stability, s.phase3_pairwise = (lambda: p3.copy()), (lambda: p3v.copy()), (lambda: p3s.copy()), (lambda: p3p.copy())
    else:
        s.phase3_scores, s.phase3_curve, s.phase3_stability, s.phase3_pairwise = (lambda: p3.iloc[0:0]), (lambda: p3v.iloc[0:0]), (lambda: p3s.iloc[0:0]), (lambda: p3p.iloc[0:0])

    # ---------------------------------------------------------------- Person 2's sowing windows (made up)
    sw = pd.DataFrame({
        "claim_id": ["w1", "w2", "w3", "w4"], "district_name": ["Belgaum", "Belgaum", "Bagalkot", "Gadag"],
        "census_code_2011": [555, 555, 556, 557], "crop_plan": ["Groundnut", "Sorghum <b>x</b>", "Greengram", "Cotton"],
        "window_text": ["1 st June to 30 th June", None, "14 th May to 17 th June", "2 nd fortnight of June"],
        "start_doy": [152, 160, 134, 167], "end_doy": [181, 190, 168, 181], "hist_years": [30, 30, 30, 30],
        "hist_compat_pct": [80.0, 30.0, 26.7, 60.0], "recent_years": [15, 15, 15, 15], "recent_compat_pct": [86.7, 40.0, 40.0, 46.7],
        "change_pp": [6.7, 10.0, 13.3, -13.3], "status": ["compatible", "less_suitable", "less_suitable", "less_suitable"],
        "shift_days": [0, 10, -7, 14], "test_orig_pct": [80.0, 40.0, 60.0, 40.0], "test_shifted_pct": [80.0, 60.0, 60.0, 20.0],
        "test_change_pp": [0.0, 20.0, 0.0, -20.0]})
    rq = pd.DataFrame([{"analysis_set": "primary_375", "n_windows": 375, "train_orig_pct": 72.35, "train_shifted_pct": 79.73, "train_change_pp": 7.39,
                        "test_orig_pct": 82.56, "test_shifted_pct": 84.11, "test_change_pp": 1.55, "ci_low_pp": 0.587, "ci_high_pp": 2.507,
                        "wilcoxon_p": 0.0016, "improved": 41, "worsened": 16, "unchanged": 318, "shift_zero": 178, "shift_earlier": 43, "shift_later": 154}])
    s.sowing_windows = (lambda: sw.copy()) if sowing else (lambda: sw.iloc[0:0])
    s.sowing_rq2 = (lambda: rq.copy()) if sowing else (lambda: rq.iloc[0:0])
    return s
