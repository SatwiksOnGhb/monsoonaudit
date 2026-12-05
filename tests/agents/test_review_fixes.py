"""Regression tests for bugs found in the 4 Nov code review."""
import json
import os
from pathlib import Path

import numpy as np

os.environ["AGENT_TOOLS"] = "mock"

from src.agents import adapters, prompts  # noqa: E402
from src.agents.contracts import NEE, SUPPORTED, load_rules  # noqa: E402
from src.agents.fake_llm import make_fake_llm  # noqa: E402
from src.agents.llm_client import FakeLLM  # noqa: E402
from src.agents.numbers import flatten_numbers, matches, round_struct  # noqa: E402
from src.agents.pipeline import check_claim  # noqa: E402
from src.agents.synthesizer import _fmt, draft_update, score  # noqa: E402

CLAIMS = {c["claim_id"]: c for c in map(json.loads, (Path(__file__).parent / "claims_mock.jsonl").read_text().splitlines())}
RULES = load_rules()


def test_synth_prompt_shows_single_braces():
    text = prompts.load("synthesizer")
    assert "{PLAN}" in text and "{{" not in text


def test_llm_echoing_prompt_template_is_accepted():
    # A real LLM copies the template it is shown; that must not be rejected.
    reply = "The plan says {PLAN}. Data for {YEARS} shows {F3}. Suggested update: plan for less rain."
    v = check_claim(CLAIMS["9001-001"], make_fake_llm(), RULES, "agents").model_dump()
    note = draft_update(CLAIMS["9001-001"], v, FakeLLM(lambda a, m, t: {"content": reply}))
    assert note.endswith("plan for less rain.") and "{" not in note


def test_small_values_not_shown_as_zero():
    assert _fmt(0.004) == "0.004" and _fmt(700.0) == "700" and _fmt(-20.5) == "-20.5"
    assert _fmt(np.int64(3)) == "3" and _fmt(0.0) == "0"


def test_numpy_values_are_numbers():
    assert flatten_numbers({"rank": np.int64(3), "mean": np.float64(701.25)}) == [3.0, 701.25]
    assert round_struct({"a": np.float32(1.04)}) == round_struct({"a": 1.0})


def test_half_up_rounding():
    assert matches(21, [20.5]) and matches(20, [20.5]) and not matches(22, [20.5])


def test_errors_not_counted_in_score():
    L = adapters.out_label
    vs = [{"label": L(SUPPORTED), "verifier": "passed"}] * 8 + [{"label": L(NEE), "verifier": "error"}] * 5
    s = score(vs)
    assert s["n_claims"] == 8 and s["not_enough_evidence"] == 0 and s["confidence"] == "high"


def test_no_evidence_skips_verifier():
    calls = []
    base = make_fake_llm()
    inner = base.responder

    def spy(agent, msgs, tools):
        calls.append(agent)
        return inner(agent, msgs, tools)
    base.responder = spy
    claim = {**CLAIMS["9001-004"], "census_code_2011": 1234, "claim_id": "1234-001"}
    v = check_claim(claim, base, RULES, "agents")
    assert v.label == adapters.out_label(NEE) and v.rounds == 1
    assert "verifier" not in calls


# ---- 9 Nov fixes after the first real qwen3 runs ----
def test_sowing_window_gets_day_of_year():
    from src.agents.contracts import claim_view
    v = claim_view({"claim_id": "x", "claim_type": "sowing_window", "text": "t",
                    "params": {"crop": "Maize", "start_date": "08-05", "end_date": "07-07"}})
    assert (v["window_start_doy"], v["window_end_doy"]) == (128, 188)


def test_judge_sees_verifier_reason_on_retry():
    seen = []
    base = make_fake_llm({"judge": lambda c, e, o: json.dumps({**json.loads(o), "explanation": "Rain fell 99.9% [" + json.loads(o)["cited_call_ids"][0] + "]."})})
    inner = base.responder

    def spy(agent, msgs, tools):
        if agent == "judge":
            seen.append(json.loads(msgs[1]["content"]).get("previous_label_rejected_because"))
        return inner(agent, msgs, tools)
    base.responder = spy
    check_claim(CLAIMS["9001-001"], base, RULES, "agents")
    assert seen[0] is None and seen[1] and "99.9" in seen[1]


def test_draft_with_template_leftovers_rejected():
    v = check_claim(CLAIMS["9001-001"], make_fake_llm(), RULES, "agents").model_dump()
    bad = "The plan says {PLAN}. Data for {YEARS} shows <what the facts show>. Suggested update: revise."
    note = draft_update(CLAIMS["9001-001"], v, FakeLLM(lambda a, m, t: {"content": bad}))
    assert "<" not in note and note.startswith("The plan says")


def test_crop_count_has_no_unit():
    from src.agents.synthesizer import _unit
    assert _unit("n_crops", {}, {"units": "ha"}) == ""


def test_years_from_the_rules_may_be_quoted():
    from src.agents.contracts import JudgeOutput
    from src.agents.investigator import investigate
    from src.agents.verifier import code_check
    ev = investigate(CLAIMS["9001-009"], make_fake_llm())
    j = JudgeOutput(label=NEE, explanation="Castor was not recorded from 2011-12 to 2022-23 [c1].", cited_call_ids=["c1"])
    assert not code_check(CLAIMS["9001-009"], j, ev)[0]          # without the rules: rejected
    assert code_check(CLAIMS["9001-009"], j, ev, rules=RULES)[0]  # with them: fine


def test_draft_source_is_recorded_and_fallback_leads_with_area_change():
    from src.agents.synthesizer import synthesize
    v = check_claim(CLAIMS["9001-005"], make_fake_llm(), RULES, "agents").model_dump()  # jowar, contradicted
    bad = FakeLLM(lambda a, m, t: {"content": "Rain fell 45% since 2011."})
    res = synthesize(CLAIMS, [v], bad, "mock", "agents", 9001)
    d = res["draft_updates"][0]
    assert d["source"] == "fallback (missing {PLAN})"
    assert "Jowar area change: -70%" in d["update"]
    good = make_fake_llm()
    assert synthesize(CLAIMS, [v], good, "mock", "agents", 9001)["draft_updates"][0]["source"] == "llm"


def test_rejected_draft_text_is_kept():
    from src.agents.synthesizer import synthesize
    v = check_claim(CLAIMS["9001-005"], make_fake_llm(), RULES, "agents").model_dump()
    bad = FakeLLM(lambda a, m, t: {"content": "The plan says {PLAN}. Data shows <what the facts show>."})
    d = synthesize(CLAIMS, [v], bad, "mock", "agents", 9001)["draft_updates"][0]
    assert d["source"].startswith("fallback (template") and "<what the facts show>" in d["rejected_text"]


def test_draft_copying_hidden_numbers_rejected():
    v = check_claim(CLAIMS["9001-001"], make_fake_llm(), RULES, "agents").model_dump()
    for bad in ("The plan says {PLAN}. Data for {YEARS} shows N days outside the window. Suggested update: fix.",
                "The plan says {PLAN}. Data for {YEARS} shows [number] more days. Suggested update: fix."):
        info = {}
        draft_update(CLAIMS["9001-001"], v, FakeLLM(lambda a, m, t, b=bad: {"content": b}), info=info)
        assert info["source"].startswith("fallback (template")


# ---- Person 3's claim format ----
def test_person3_records_convert_to_contract_claims():
    rec = {"claim_id": "Karnataka/X#p7#r1", "census_code_2011": "578", "statement": "Sow ragi 1st week May - 2nd week May.",
           "claim_type": "sowing_window", "rule_type": "sowing_window", "rule_crops": [], "rule_note": None,
           "crop": "Ragi", "season": "kharif", "start_month": 5, "start_week": 1, "end_month": 6, "end_week": 4,
           "quote_parts": ["1st Week May", "2nd week May"], "page": 7, "plan_id": "Karnataka/X"}
    c = adapters.convert_claims([rec])[0]
    assert c["claim_type"] == "sowing_window" and c["census_code_2011"] == 578
    assert c["params"]["start_date"] == "01-05" and c["params"]["end_date"] == "30-06" and c["params"]["season"] == "Kharif"
    multi = {**rec, "claim_id": "K#p13#r9", "rule_type": "recommended_action", "claim_type": "contingency_crop_change",
             "rule_crops": ["Ragi", "Horse-Gram"], "delay_weeks": 4, "normal_crop": "Groundnut"}
    out = adapters.convert_claims([multi])
    assert [x["claim_id"] for x in out] == ["K#p13#r9~Ragi", "K#p13#r9~Horse-Gram"]
    assert all(x["source_claim_id"] == "K#p13#r9" and x["params"]["situation"] == "delay_4w" for x in out)
    assert adapters.convert_claims([{**rec, "rule_type": None}]) == []


def test_identical_checks_are_reused(tmp_path):
    from src.agents.run import main
    rows = [json.loads(l) for l in (Path(__file__).parent / "claims_mock.jsonl").read_text().splitlines()]
    dup = {**rows[3], "claim_id": "x", "text": "Ragi again"}           # same crop + season as 9001-004
    f = tmp_path / "c.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows + [dup]))
    main(["--stage", "mock", "--districts", "9001", "--claims-file", str(f), "--fake-llm", "--out", str(tmp_path)])
    vs = [json.loads(l) for l in (tmp_path / "mock/9001/verdicts_agents.jsonl").read_text().splitlines()]
    assert vs[-1]["reused_from"] == "9001-004" and vs[-1]["label"] == vs[3]["label"]
    res = json.loads((tmp_path / "mock/district_results.jsonl").read_text().splitlines()[0])
    assert res["checks_run"] == 10 and res["n_claims"] == 11
