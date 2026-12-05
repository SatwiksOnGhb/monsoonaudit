import json
import os
from pathlib import Path

os.environ["AGENT_TOOLS"] = "mock"

from src.agents.contracts import CONTRADICTED, NEE, SUPPORTED, load_rules  # noqa: E402
from src.agents.fake_llm import make_fake_llm  # noqa: E402
from src.agents.investigator import investigate  # noqa: E402
from src.agents.judge import judge  # noqa: E402
from src.agents.llm_client import FakeLLM  # noqa: E402

CLAIMS = {c["claim_id"]: c for c in map(json.loads, (Path(__file__).parent / "claims_mock.jsonl").read_text().splitlines())}
RULES = load_rules()


def _ev(cid):
    return investigate(CLAIMS[cid], make_fake_llm())


def _llm(*replies):
    it = iter(replies)
    calls = []

    def respond(agent, msgs, tools):
        calls.append(agent)
        return {"content": next(it)}
    llm = FakeLLM(respond)
    llm.calls = calls
    return llm


def test_valid_output_is_accepted():
    ev = _ev("9001-001")
    out = judge(CLAIMS["9001-001"], ev, _llm(json.dumps(
        {"label": CONTRADICTED, "explanation": "Rain fell 20.5% with corrected p 0.004 [c1].",
         "cited_call_ids": ["c1"]})), RULES)
    assert out.label == CONTRADICTED and out.cited_call_ids == ["c1"]


def test_json_inside_code_fence_is_read():
    reply = '```json\n{"label": "supported", "explanation": "Ragi ranks 1 [c1].", "cited_call_ids": ["c1"]}\n```'
    assert judge(CLAIMS["9001-004"], _ev("9001-004"), _llm(reply), RULES).label == SUPPORTED


def test_bad_label_gets_one_retry():
    bad = json.dumps({"label": "true", "explanation": "x", "cited_call_ids": []})
    good = json.dumps({"label": SUPPORTED, "explanation": "Ragi ranks 1 [c1].", "cited_call_ids": ["c1"]})
    llm = _llm(bad, good)
    assert judge(CLAIMS["9001-004"], _ev("9001-004"), llm, RULES).label == SUPPORTED
    assert len(llm.calls) == 2


def test_two_bad_outputs_give_nee():
    bad = "I think it is supported."
    assert judge(CLAIMS["9001-004"], _ev("9001-004"), _llm(bad, bad), RULES).label == NEE


def test_more_than_three_sentences_rejected():
    long = json.dumps({"label": SUPPORTED, "explanation": "A. B. C. D.", "cited_call_ids": []})
    assert judge(CLAIMS["9001-004"], _ev("9001-004"), _llm(long, long), RULES).label == NEE


def test_unknown_call_id_rejected():
    bad = json.dumps({"label": SUPPORTED, "explanation": "Ragi ranks 1 [c9].", "cited_call_ids": ["c9"]})
    assert judge(CLAIMS["9001-004"], _ev("9001-004"), _llm(bad, bad), RULES).label == NEE


def test_numbers_without_citation_rejected():
    bad = json.dumps({"label": SUPPORTED, "explanation": "Ragi ranks 1.", "cited_call_ids": []})
    assert judge(CLAIMS["9001-004"], _ev("9001-004"), _llm(bad, bad), RULES).label == NEE


def test_no_values_gives_nee_without_llm():
    llm = _llm()
    ev = [{"call_id": "c1", "tool": "crop_area_change", "args": {}, "value": None}]
    out = judge(CLAIMS["9001-004"], ev, llm, RULES)
    assert out.label == NEE and llm.calls == []


def test_long_series_are_shortened_for_llm():
    seen = {}

    def respond(agent, msgs, tools):
        seen["user"] = msgs[1]["content"]
        return {"content": json.dumps({"label": NEE, "explanation": "Unclear.", "cited_call_ids": []})}
    ev = investigate(CLAIMS["9001-006"], make_fake_llm())  # monsoon_onset has 15 per-year values
    judge(CLAIMS["9001-006"], ev, FakeLLM(respond), RULES)
    assert "items; first and last shown" in seen["user"]
