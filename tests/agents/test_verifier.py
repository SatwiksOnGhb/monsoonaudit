import json
import os
from pathlib import Path

os.environ["AGENT_TOOLS"] = "mock"

from src.agents import adapters  # noqa: E402
from src.agents.contracts import CONTRADICTED, NEE, SUPPORTED, JudgeOutput, load_rules  # noqa: E402
from src.agents.fake_llm import make_fake_llm  # noqa: E402
from src.agents.investigator import investigate  # noqa: E402
from src.agents.llm_client import FakeLLM  # noqa: E402
from src.agents.pipeline import check_claim  # noqa: E402
from src.agents.verifier import code_check, llm_check  # noqa: E402

CLAIMS = {c["claim_id"]: c for c in map(json.loads, (Path(__file__).parent / "claims_mock.jsonl").read_text().splitlines())}
RULES = load_rules()


def J(label, text, ids=("c1",)):
    return JudgeOutput(label=label, explanation=text, cited_call_ids=list(ids))


# ---------- code step ----------
def test_correct_numbers_pass():
    ev = investigate(CLAIMS["9001-001"], make_fake_llm())  # change -20.5, p_adj 0.004
    assert code_check(CLAIMS["9001-001"], J(CONTRADICTED, "Rain fell 20.5% with p 0.004 [c1]."), ev)[0]


def test_rounded_number_passes():
    ev = investigate(CLAIMS["9001-001"], make_fake_llm())
    assert code_check(CLAIMS["9001-001"], J(CONTRADICTED, "Rain fell about 20% [c1]."), ev)[0]


def test_invented_number_caught():
    ev = investigate(CLAIMS["9001-001"], make_fake_llm())
    ok, reason = code_check(CLAIMS["9001-001"], J(CONTRADICTED, "Rain fell 37.4% [c1]."), ev)
    assert not ok and "37.4" in reason


def test_rule_threshold_allowed():
    ev = investigate(CLAIMS["9001-001"], make_fake_llm())
    assert code_check(CLAIMS["9001-001"], J(CONTRADICTED, "A 20.5% drop [c1] is above the 10% limit."), ev)[0]


def test_claim_numbers_allowed():
    ev = investigate(CLAIMS["9001-001"], make_fake_llm())  # plan says 700 mm
    assert code_check(CLAIMS["9001-001"], J(CONTRADICTED, "The plan's 700 mm is now 20.5% lower [c1]."), ev)[0]


def test_number_from_uncited_call_caught():
    ev = investigate(CLAIMS["9001-004"], make_fake_llm())  # c1 top_crops, c2 crop_area_change (-20.8)
    ok, _ = code_check(CLAIMS["9001-004"], J(SUPPORTED, "Ragi area changed -20.8% [c1].", ["c1"]), ev)
    assert not ok


def test_missing_call_id_caught():
    ev = investigate(CLAIMS["9001-001"], make_fake_llm())
    assert not code_check(CLAIMS["9001-001"], J(CONTRADICTED, "x [c7].", ["c7"]), ev)[0]


def test_tampered_tool_value_caught_on_rerun():
    ev = investigate(CLAIMS["9001-001"], make_fake_llm())
    ev[0] = {**ev[0], "value": {**ev[0]["value"], "change": -45.0}}
    ok, reason = code_check(CLAIMS["9001-001"], J(CONTRADICTED, "Rain fell 45% [c1]."), ev)
    assert not ok and "different value" in reason


# ---------- LLM step ----------
def test_llm_step_reads_answer():
    ev = investigate(CLAIMS["9001-001"], make_fake_llm())
    yes = FakeLLM(lambda a, m, t: {"content": '{"follows_rule": true, "reason": ""}'})
    no = FakeLLM(lambda a, m, t: {"content": '{"follows_rule": false, "reason": "rule gives contradicted"}'})
    j = J(SUPPORTED, "Rain fell 20.5% [c1].")
    assert llm_check(CLAIMS["9001-001"], j, ev, yes, RULES)[0]
    assert llm_check(CLAIMS["9001-001"], j, ev, no, RULES) == (False, "rule gives contradicted")


def test_unreadable_llm_step_fails_safe():
    ev = investigate(CLAIMS["9001-001"], make_fake_llm())
    junk = FakeLLM(lambda a, m, t: {"content": "looks fine to me"})
    assert not llm_check(CLAIMS["9001-001"], J(SUPPORTED, "ok."), ev, junk, RULES)[0]


# ---------- retry loop ----------
def test_good_claim_passes_first_round():
    v = check_claim(CLAIMS["9001-001"], make_fake_llm(), RULES, "agents")
    assert v.verifier == "passed" and v.rounds == 1


def test_fixed_on_retry():
    state = {"n": 0}

    def wrong_once(claim, ev, out):
        state["n"] += 1
        if state["n"] == 1:
            d = json.loads(out)
            d["explanation"] = "Rain fell 99.9% [c1]."
            return json.dumps(d)
        return out
    v = check_claim(CLAIMS["9001-001"], make_fake_llm({"judge": wrong_once}), RULES, "agents")
    assert v.verifier == "passed" and v.rounds == 2
    assert v.evidence[0]["call_id"] == "c2"  # call_ids stay unique across rounds


def test_feedback_reaches_investigator():
    seen = []
    base = make_fake_llm({"judge": lambda c, e, o: json.dumps({**json.loads(o), "explanation": "Rain fell 99.9% [" + json.loads(o)["cited_call_ids"][0] + "]."})})
    inner = base.responder

    def spy(agent, msgs, tools):
        if agent == "investigator":
            seen.append(msgs[1]["content"])
        return inner(agent, msgs, tools)
    base.responder = spy
    check_claim(CLAIMS["9001-001"], base, RULES, "agents")
    assert any("rejected by the Verifier" in s and "99.9" in s for s in seen)


def test_still_wrong_after_two_retries_is_disputed():
    def always_wrong(c, ev, out):
        d = json.loads(out)
        d["explanation"] = f"Rain fell 99.9% [{d['cited_call_ids'][0]}]."
        return json.dumps(d)
    v = check_claim(CLAIMS["9001-001"], make_fake_llm({"judge": always_wrong}), RULES, "agents")
    assert v.verifier == "disputed" and v.rounds == 3 and v.label == adapters.out_label(NEE)


def test_no_verifier_mode_skips_checks():
    def always_wrong(c, ev, out):
        return json.dumps({**json.loads(out), "explanation": "Rain fell 99.9% [c1]."})
    v = check_claim(CLAIMS["9001-001"], make_fake_llm({"judge": always_wrong}), RULES, "agents_noverifier",
                    use_verifier=False)
    assert v.verifier == "skipped" and v.rounds == 1 and v.label == adapters.out_label(CONTRADICTED)
