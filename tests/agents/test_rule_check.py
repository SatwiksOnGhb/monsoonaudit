"""Code rule check (rule_check.py) and its use in the Verifier; Judge error logging."""
import json
import os
from pathlib import Path

os.environ["AGENT_TOOLS"] = "mock"

from src.agents import adapters  # noqa: E402
from src.agents.contracts import CONTRADICTED, NEE, SUPPORTED, load_rules  # noqa: E402
from src.agents.fake_llm import make_fake_llm  # noqa: E402
from src.agents.pipeline import check_claim  # noqa: E402
from src.agents.rule_check import rule_label, same_crop  # noqa: E402
from src.agents.run import run_versions, system_name  # noqa: E402

CLAIMS = {c["claim_id"]: c for c in map(json.loads, (Path(__file__).parent / "claims_mock.jsonl").read_text().splitlines())}
RULES = load_rules()


def ev(tool, args, value, cid="c1", note=""):
    e = {"tool": tool, "args": args, "value": value, "call_id": cid}
    if note:
        e["note"] = note
    return e


def ranking(*crops):
    return {"ranking": [{"rank": i + 1, "crop": c, "area_ha": 1000.0 - i} for i, c in enumerate(crops)]}


TOP = {"first_year": 2020, "last_year": 2022, "season": "Kharif"}
CROPS15 = ["Ragi", "Rice", "Maize", "Groundnut", "Horse-Gram", "Cotton(Lint)", "Jowar", "Soyabean", "Onion",
           "Sunflower", "Arhar/Tur", "Bajra", "Urad", "Sesamum", "Niger Seed"]


def crop_claim(crop, season="Kharif"):
    return {"claim_type": "normal_crop", "params": {"crop": crop, "season": season}}


def cmp_claim(change, p, t="rainfall_normal"):
    measure = "seasonal_rainfall" if t == "rainfall_normal" else "onset_day"
    c = {"claim_type": t, "params": {"period": "monsoon", "metric": "rainfall_mm"} if t == "rainfall_normal" else {}}
    e = [ev("compare_periods", {"measure": measure, "old": [1981, 2010], "recent": [2011, 2025]},
            {"change": change, "p_adj": p})]
    return c, e


# ---------- rainfall / onset ----------
def test_rainfall_rules():
    assert rule_label(*cmp_claim(-20.5, 0.004))[0] == CONTRADICTED
    assert rule_label(*cmp_claim(-20.5, 0.2))[0] == SUPPORTED
    assert rule_label(*cmp_claim(4.0, 0.001))[0] == SUPPORTED
    c, _ = cmp_claim(0, 0)
    assert rule_label(c, [ev("compare_periods", {"measure": "seasonal_rainfall", "old": [1981, 2010],
                                                 "recent": [2011, 2025]}, None), ev("seasonal_rainfall", {}, {"mean": 3}, "c2")])[0] == NEE


def test_onset_rules():
    assert rule_label(*cmp_claim(9.1, 0.004, "onset_normal"))[0] == CONTRADICTED
    assert rule_label(*cmp_claim(6.9, 0.001, "onset_normal"))[0] == SUPPORTED


def test_rainy_days_now_checked():
    c = {"claim_type": "rainfall_normal", "params": {"period": "monsoon", "metric": "rainy_days", "value": 40}}
    e = [ev("compare_periods", {"measure": "sw_monsoon_rainy_days", "old": [1981, 2010], "recent": [2011, 2025]},
            {"old_mean": 41.0, "change": 3.0, "p_adj": 0.5})]
    assert rule_label(c, e)[0] == SUPPORTED
    c["params"]["value"] = 30  # 26.8% and 11 days away from 41
    assert rule_label(c, e)[0] == CONTRADICTED


def rain_claim(plan, period="monsoon"):
    return {"claim_type": "rainfall_normal", "params": {"period": period, "metric": "rainfall_mm", "value": plan}}


def rain_ev(old_mean, change, p, measure="seasonal_rainfall"):
    return [ev("compare_periods", {"measure": measure, "old": [1981, 2010], "recent": [2011, 2025]},
               {"old_mean": old_mean, "change": change, "p_adj": p})]


def test_plan_figure_rule():
    assert rule_label(rain_claim(700), rain_ev(720.0, 4.0, 0.6))[0] == SUPPORTED       # 2.8% away
    assert rule_label(rain_claim(1120), rain_ev(720.0, 4.0, 0.6))[0] == CONTRADICTED   # planted x1.6
    assert rule_label(rain_claim(700), rain_ev(720.0, 15.0, 0.01))[0] == CONTRADICTED  # change part
    # winter: 16.6 vs 7.2 mm is 130% but only 9.4 mm -> below the 10 mm floor
    assert rule_label(rain_claim(16.6, "winter"), rain_ev(7.2, -5.0, 0.6, "winter_rainfall"))[0] == SUPPORTED


def test_plan_onset_rule():
    c = {"claim_type": "onset_normal", "params": {"onset_month": 6, "onset_week_of_month": 1}}  # doy 152-158
    e = lambda old: [ev("compare_periods", {"measure": "onset_day", "old": [1981, 2010], "recent": [2011, 2025]},
                        {"old_median": old, "change": 2.0, "p_adj": 0.8})]
    assert rule_label(c, e(160.0))[0] == SUPPORTED     # 2 days after the week
    assert rule_label(c, e(185.0))[0] == CONTRADICTED  # 27 days after (planted: moved 4 weeks)


# ---------- normal crop ----------
def test_normal_crop_rules():
    top = ev("top_crops", TOP, ranking(*CROPS15))
    chg = lambda crop, pct: ev("crop_area_change", {"crop": crop, "season": "Kharif"}, {"change_pct": pct}, "c2")
    assert rule_label(crop_claim("Rice"), [top, chg("Rice", -30.1)])[0] == SUPPORTED
    assert rule_label(crop_claim("Rice"), [top, chg("Rice", -54.1)])[0] == CONTRADICTED
    assert rule_label(crop_claim("Cotton(Lint)"), [top, chg("Cotton(Lint)", -28.5)])[0] == NEE   # rank 6
    assert rule_label(crop_claim("Arhar/Tur"), [top, chg("Arhar/Tur", -30.8)])[0] == CONTRADICTED  # rank 11
    assert rule_label(crop_claim("Niger Seed"), [top, chg("Niger Seed", 146.6)])[0] == CONTRADICTED  # rank 15
    assert rule_label(crop_claim("Mango"), [top])[0] == NEE            # missing from crop data (rules v2)
    missing = ev("crop_area_change", {"crop": "Mango", "season": "Kharif"}, None, "c2",
                 "crop 'Mango': no data after 2010 in the state (missing data)")
    assert rule_label(crop_claim("Mango"), [top, missing])[0] == NEE
    elsewhere = ev("crop_area_change", {"crop": "Cowpea(Lobia)", "season": "Kharif"}, None, "c2",
                   "crop 'Cowpea(Lobia)' never recorded in district (grown elsewhere in the state 2011-2022)")
    assert rule_label(crop_claim("Cowpea(Lobia)"), [top, elsewhere])[0] == CONTRADICTED
    low = ev("crop_area_change", {"crop": "Wheat", "season": "Kharif"}, {"change_pct": 5, "recent_mean_ha": 40}, "c2")
    assert rule_label(crop_claim("Wheat"), [top, low])[0] == CONTRADICTED  # in data, below the top-15 list
    assert rule_label(crop_claim("Rice"), [top])[0] == NEE             # no area change
    assert rule_label(crop_claim("Horsegram"), [top, chg("Horsegram", 5)])[0] == SUPPORTED  # spelling


def test_top_crops_for_other_season_is_ignored():
    top = ev("top_crops", {**TOP, "season": "Rabi"}, ranking("Rice"))
    chg = ev("crop_area_change", {"crop": "Rice", "season": "Kharif"}, {"change_pct": 1}, "c2")
    assert rule_label(crop_claim("Rice"), [top, chg])[0] == NEE


# ---------- sowing window ----------
def sow(start, end, doy, season="Kharif"):
    c = {"claim_type": "sowing_window", "params": {"start_date": start, "end_date": end, "season": season}}
    return c, [ev("monsoon_onset", {"first_year": 2011, "last_year": 2025}, {"median_doy": doy})]


def test_sowing_rules():
    assert rule_label(*sow("01-05", "21-06", 155.5))[0] == SUPPORTED     # 121-172
    assert rule_label(*sow("01-06", "14-07", 196.5))[0] == NEE           # 1.5 days after 195
    assert rule_label(*sow("01-06", "14-07", 203.0))[0] == CONTRADICTED  # 8 days after
    assert rule_label(*sow("01-10", "31-10", 160.0, "Rabi"))[0] == NEE  # rules v2: Kharif only


# ---------- recommended action ----------
def rec(crop):
    return {"claim_type": "recommended_action", "params": {"recommended_crop": crop}}


def test_recommended_rules():
    top = ev("top_crops", TOP, ranking(*CROPS15))
    ds = lambda crop, v: ev("drought_shift", {"crop": crop, "season": "Kharif"}, v, "c3",
                            "" if v else "needs deficient years")
    assert rule_label(rec("Sunflower"), [top, ds("Sunflower", {"shift_pp": 1.2})])[0] == SUPPORTED
    assert rule_label(rec("Sunflower"), [top, ds("Sunflower", None)])[0] == NEE
    assert rule_label(rec("Groundnut"), [top, ds("Groundnut", None)])[0] == NEE  # not crop-rule logic
    never = ev("crop_area_change", {"crop": "Castor", "season": "Kharif"}, None, "c2",
               "crop 'Castor' never recorded in district")
    assert rule_label(rec("Castor"), [top, never])[0] == CONTRADICTED
    zero = ev("crop_area_change", {"crop": "Peas & Beans (Pulses)", "season": "Kharif"},
              {"recent_mean_ha": 0.0, "change_pct": -100}, "c2")
    assert rule_label(rec("Peas & Beans (Pulses)"), [top, zero])[0] == NEE  # recorded before, not never


def test_same_crop_aliases():
    assert same_crop("Paddy", "Rice") and same_crop("Redgram", "Arhar/Tur") and not same_crop("Rice", "Ragi")


def test_unknown_type_left_to_llm():
    assert rule_label({"claim_type": "something_new"}, [ev("x", {}, 1)])[0] is None


# ---------- in the loop ----------
def flip_label_once(label):
    state = {"n": 0}

    def f(claim, ev_, out):
        state["n"] += 1
        if state["n"] == 1:
            return json.dumps({**json.loads(out), "label": label})
        return out
    return f


def test_wrong_label_sent_back_then_fixed():
    v = check_claim(CLAIMS["9001-001"], make_fake_llm({"judge": flip_label_once(SUPPORTED)}), RULES, "agents")
    assert v.verifier == "passed" and v.rounds == 2 and v.label == adapters.out_label(CONTRADICTED)
    assert v.rule_checks[0] == {"round": 1, "judge": SUPPORTED, "rules": CONTRADICTED, "why": v.rule_checks[0]["why"]}
    assert v.rule_checks[1]["judge"] == v.rule_checks[1]["rules"] == CONTRADICTED


def test_feedback_names_rule_label():
    seen = []
    base = make_fake_llm({"judge": lambda c, e, o: json.dumps({**json.loads(o), "label": SUPPORTED})})
    inner = base.responder

    def spy(agent, msgs, tools):
        if agent == "judge":
            seen.append(msgs[1]["content"])
        return inner(agent, msgs, tools)
    base.responder = spy
    v = check_claim(CLAIMS["9001-001"], base, RULES, "agents")
    assert v.verifier == "disputed" and v.label == adapters.out_label(NEE)
    assert any('rules give \\"contradicted\\"' in s for s in seen[1:])


def test_no_rule_check_keeps_old_behaviour():
    agents = []
    llm = make_fake_llm()
    inner = llm.responder
    llm.responder = lambda a, m, t: (agents.append(a), inner(a, m, t))[1]
    v = check_claim(CLAIMS["9001-001"], llm, RULES, "agents_norulecheck", use_rule_check=False)
    assert v.rule_checks == [] and "verifier" in agents  # LLM Verifier does the rule logic


def test_code_agreement_skips_llm_verifier():
    agents = []
    base = make_fake_llm()
    inner = base.responder
    base.responder = lambda a, m, t: (agents.append(a), inner(a, m, t))[1]
    check_claim(CLAIMS["9001-001"], base, RULES, "agents")
    assert "verifier" not in agents


# ---------- Judge errors are saved ----------
def test_judge_errors_saved():
    def broken(c, e, o):
        return "not json at all"
    v = check_claim(CLAIMS["9001-001"], make_fake_llm({"judge": broken}), RULES, "agents")
    assert v.explanation.startswith("Judge output was invalid twice") or v.verifier == "disputed"
    assert v.judge_errors and v.judge_errors[0]["round"] == 1 and v.judge_errors[0]["attempt"] == 1
    assert "not json at all" in v.judge_errors[0]["raw"] and v.judge_errors[0]["error"]


def test_judge_error_then_valid_is_saved_too():
    state = {"n": 0}

    def once(c, e, o):
        state["n"] += 1
        return '{"label": "maybe"}' if state["n"] == 1 else o
    v = check_claim(CLAIMS["9001-001"], make_fake_llm({"judge": once}), RULES, "agents")
    assert v.verifier == "passed" and len(v.judge_errors) == 1 and "label" in v.judge_errors[0]["error"]


# ---------- runner ----------
def test_system_names_and_versions():
    assert system_name(False, False, True) == "agents_norulecheck"
    assert system_name(True, False, True) == "agents_noverifier"
    assert run_versions("r")["rule_check"] == "v3" and run_versions("r", False)["rule_check"] == "off"


# ---------- Judge is told which call_ids exist ----------
def test_judge_gets_valid_call_ids_and_retry_hint():
    seen, state = [], {"n": 0}
    base = make_fake_llm()
    inner = base.responder

    def spy(agent, msgs, tools):
        if agent == "judge":
            seen.append(msgs)
            state["n"] += 1
            if state["n"] == 1:
                return {"content": json.dumps({"label": CONTRADICTED, "explanation": "Fell 20.0% [c9].",
                                               "cited_call_ids": ["c9"]}), "tool_calls": []}
        return inner(agent, msgs, tools)
    base.responder = spy
    v = check_claim(CLAIMS["9001-001"], base, RULES, "agents")
    assert json.loads(seen[0][1]["content"])["valid_call_ids"] == ["c1"]
    assert "Valid call_ids are ['c1']" in seen[1][-1]["content"]
    assert v.verifier == "passed" and v.judge_errors[0]["error"].startswith("ValueError: cited unknown")



# ---------- reason field ----------
def test_acceptable_reasons():
    from src.agents.rule_check import acceptable_reasons
    assert acceptable_reasons(rain_claim(1120), rain_ev(720.0, 4.0, 0.6)) == {"plan_figure"}
    assert acceptable_reasons(rain_claim(700), rain_ev(720.0, 15.0, 0.01)) == {"recent_data"}
    assert acceptable_reasons(rain_claim(1120), rain_ev(720.0, 15.0, 0.01)) == {"plan_figure", "recent_data"}
    assert acceptable_reasons(crop_claim("Rice"), []) == {"recent_data"}


def test_wrong_reason_sent_back_then_fixed():
    state = {"n": 0}

    def bad_reason_once(claim, ev_, out):
        state["n"] += 1
        d = json.loads(out)
        if state["n"] == 1:
            d["reason"] = "plan_figure"  # 9001-001 is contradicted by recent data
        return json.dumps(d)
    v = check_claim(CLAIMS["9001-001"], make_fake_llm({"judge": bad_reason_once}), RULES, "agents")
    assert v.verifier == "passed" and v.rounds == 2 and v.reason == "recent_data"


def test_reason_only_kept_for_contradicted():
    v = check_claim(CLAIMS["9001-004"], make_fake_llm(), RULES, "agents")
    assert v.label != "contradicted" and v.reason is None


def test_nee_by_rule_skips_llm():
    calls = []
    llm = make_fake_llm()
    inner = llm.responder
    llm.responder = lambda a, m, t: (calls.append(a), inner(a, m, t))[1]
    c = {**CLAIMS["9001-005"], "check_status": "nee_by_rule"}
    v = check_claim(c, llm, RULES, "agents")
    assert v.label == "not_enough_evidence" and v.verifier == "skipped" and calls == []
    assert v.check_status == "nee_by_rule"


def test_not_checkable_claims_dropped():
    from src.agents.adapters import from_p3
    row = {"claim_id": "x", "census_code_2011": 578, "statement": "s", "rule_type": "normal_crop",
           "rule_crops": ["Rice"], "check_status": "not_checkable"}
    assert from_p3(row) == []



# ---------- 11 Nov fixes ----------
def test_investigator_nudged_then_falls_back():
    from src.agents.investigator import investigate
    seen = []
    base = make_fake_llm()
    inner = base.responder

    def texty(agent, msgs, tools):
        if agent == "investigator":
            seen.append(msgs[-1]["content"])
            return {"content": "I will check the onset."}  # never calls a tool
        return inner(agent, msgs, tools)
    base.responder = texty
    ev = investigate(CLAIMS["9001-003"], base)
    assert any("You made no tool call" in s for s in seen)  # nudged once
    assert ev and ev[0]["tool"] == "compare_periods" and ev[0]["auto"] is True


def test_plan_gap_percentage_allowed_in_explanation():
    from src.agents.contracts import JudgeOutput
    from src.agents.verifier import code_check
    claim = {"claim_id": "x", "census_code_2011": 9001, "claim_type": "rainfall_normal", "text": "",
             "params": {"period": "monsoon", "metric": "rainfall_mm", "value": 130.8}}
    ev_ = [{"tool": "compare_periods", "args": {"measure": "seasonal_rainfall", "old": [1981, 2010],
            "recent": [2011, 2025]}, "value": {"old_mean": 100.1, "change": 2.0, "p_adj": 0.5}, "call_id": "c3"}]
    j = JudgeOutput(label="contradicted", reason="plan_figure",
                    explanation="The plan's 130.8 mm is 30.7% above the 1981-2010 mean of 100.1 mm [c3].",
                    cited_call_ids=["c3"])
    assert code_check(claim, j, ev_, rerun=False)[0]
    bad = j.model_copy(update={"explanation": "The plan's 130.8 mm is 41.2% above the mean of 100.1 mm [c3]."})
    assert not code_check(claim, bad, ev_, rerun=False)[0]
