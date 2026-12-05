"""The real OpenAI-compatible client, fed API-shaped replies (no network, no key)."""
import json
import os
from pathlib import Path

import pytest

os.environ["AGENT_TOOLS"] = "mock"
openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx")

from src.agents.contracts import load_rules  # noqa: E402
from src.agents.llm_client import LLMLogger, OpenAICompatLLM  # noqa: E402
from src.agents.pipeline import check_claim  # noqa: E402

CLAIM = json.loads((Path(__file__).parent / "claims_mock.jsonl").read_text().splitlines()[0])


def _reply(content=None, tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


def make_llm(replies, seen):
    """Real OpenAI SDK pointed at a fake HTTP server that returns `replies` in order."""
    it = iter(replies)

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=next(it))
    llm = OpenAICompatLLM({"model": "m", "base_url": "http://fake/v1", "api_key_env": "NOPE", "max_retries": 0})
    llm.client = openai.OpenAI(base_url="http://fake/v1", api_key="x",
                               http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return llm


def test_full_claim_through_real_client(tmp_path):
    tool_call = {"id": "call_1", "type": "function", "function": {
        "name": "compare_periods",
        "arguments": json.dumps({"measure": "seasonal_rainfall", "old": [1981, 2010], "recent": [2011, 2025]})}}
    replies = [
        _reply(tool_calls=[tool_call]),                       # investigator asks for a tool
        _reply("done"),                                       # investigator stops
        _reply(json.dumps({"label": "contradicted", "reason": "recent_data",  # judge
                           "explanation": "Monsoon rain fell 20.5% with corrected p 0.004 [c1], above the 10% limit.",
                           "cited_call_ids": ["c1"]})),
        _reply('{"follows_rule": true, "reason": ""}'),       # verifier
    ]
    seen = []
    llm = make_llm(replies, seen)
    llm.logger = LLMLogger(tmp_path / "log.csv", "mock", "agents")
    v = check_claim(CLAIM, llm, load_rules(), "agents")

    assert v.label == "contradicted" and v.verifier == "passed"
    assert v.evidence[0]["args"]["code"] == 9001
    # 2nd request must carry the assistant tool call and the tool result, as the API requires
    roles = [m["role"] for m in seen[1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert seen[1]["messages"][3]["tool_call_id"] == "call_1"
    assert seen[0]["temperature"] == 0 and seen[0]["tools"]
    log = (tmp_path / "log.csv").read_text().splitlines()
    assert len(log) == 4 and ",100,20," in log[1]  # header + 3 calls (code rule check agrees, so no LLM Verifier call)


def test_bad_tool_arguments_json_is_handled():
    bad = {"id": "c", "type": "function", "function": {"name": "deficient_years", "arguments": "{oops"}}
    seen = []
    llm = make_llm([_reply(tool_calls=[bad])], seen)
    r = llm.chat([{"role": "user", "content": "hi"}], [], agent="investigator")
    assert r["tool_calls"][0]["arguments"] == {"_bad_json": "{oops"}


THINK = "<think>\nThe rule says {change >= 10%}. Change is -20.5, p 0.004 so maybe {contradicted}...\n</think>\n\n"


def test_qwen3_think_section_is_removed_before_parsing(tmp_path):
    tool_call = {"id": "call_1", "type": "function", "function": {
        "name": "compare_periods",
        "arguments": json.dumps({"measure": "seasonal_rainfall", "old": [1981, 2010], "recent": [2011, 2025]})}}
    replies = [
        _reply(THINK, tool_calls=[tool_call]),
        _reply(THINK + "done"),
        _reply(THINK + json.dumps({"label": "contradicted", "reason": "recent_data", "explanation": "Rain fell 20.5% [c1].",
                                   "cited_call_ids": ["c1"]})),
        _reply(THINK + '{"follows_rule": true, "reason": ""}'),
    ]
    seen = []
    llm = make_llm(replies, seen)
    v = check_claim(CLAIM, llm, load_rules(), "agents")
    assert v.label == "contradicted" and v.verifier == "passed"
    assert all("<think>" not in json.dumps(m) for m in seen[-1]["messages"])  # not fed back into history


def test_no_think_switch_added_to_system_prompt():
    seen = []
    llm = make_llm([_reply("ok")], seen)
    llm.no_think = True
    llm.chat([{"role": "system", "content": "You are X."}, {"role": "user", "content": "hi"}], None, agent="judge")
    assert seen[0]["messages"][0]["content"].endswith("/no_think")
    assert seen[0]["reasoning_effort"] == "none"  # the switch Ollama's OpenAI endpoint honours


def test_strip_think_edge_cases():
    from src.agents.llm_client import strip_think
    assert strip_think("<think></think>\n\n{\"a\": 1}") == '{"a": 1}'
    assert strip_think("<think>never closed because max_tokens ran out") == ""
    assert strip_think(None) is None and strip_think("plain") == "plain"


def test_synthesizer_digits_in_think_do_not_reject_draft():
    from src.agents.synthesizer import draft_update
    from src.agents.fake_llm import make_fake_llm
    seen = []
    note = "The plan says {PLAN}. Data for {YEARS} shows lower rain. Suggested update: revise the normal."
    llm = make_llm([_reply("<think>F3 is -20.5%, years 1981-2025</think>" + note)], seen)
    v = check_claim(CLAIM, make_fake_llm(), load_rules(), "agents").model_dump()
    out = draft_update(CLAIM, v, llm)
    assert out.endswith("revise the normal.")
