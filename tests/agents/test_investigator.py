import json
import os
from pathlib import Path

os.environ["AGENT_TOOLS"] = "mock"

from src.agents.fake_llm import make_fake_llm  # noqa: E402
from src.agents.investigator import investigate  # noqa: E402
from src.agents.llm_client import FakeLLM  # noqa: E402

CLAIMS = [json.loads(l) for l in (Path(__file__).parent / "claims_mock.jsonl").read_text().splitlines()]


def test_each_claim_type_gets_evidence():
    for c in CLAIMS:
        ev = investigate(c, make_fake_llm())
        assert ev, c["claim_id"]
        assert all(e["args"]["code"] == 9001 for e in ev)


def test_llm_cannot_change_district():
    def wrong_code(agent, msgs, tools):
        if any(m["role"] == "tool" for m in msgs):
            return {"content": "done"}
        return {"tool_calls": [{"id": "x", "name": "compare_periods", "arguments": {
            "code": 1234, "measure": "seasonal_rainfall", "old": [1981, 2010], "recent": [2011, 2025]}}]}
    ev = investigate(CLAIMS[0], FakeLLM(wrong_code))
    assert ev[0]["args"]["code"] == 9001


def test_max_six_calls():
    turn = {"n": 0}

    def greedy(agent, msgs, tools):  # always asks for 4 NEW calls
        turn["n"] += 1
        return {"tool_calls": [{"id": f"x{turn['n']}{i}", "name": "seasonal_rainfall",
                                "arguments": {"first_year": 1990 + turn["n"] * 4 + i, "last_year": 2025}} for i in range(4)]}
    ev = investigate(CLAIMS[0], FakeLLM(greedy))
    assert len(ev) == 6


def test_unknown_tool_is_not_run():
    def bad(agent, msgs, tools):
        if any(m["role"] == "tool" for m in msgs):
            return {"content": "done"}
        return {"tool_calls": [{"id": "x", "name": "make_up_numbers", "arguments": {}}]}
    ev = investigate(CLAIMS[0], FakeLLM(bad))
    assert all(e["tool"] != "make_up_numbers" for e in ev)  # never run
    assert all(e.get("auto") for e in ev)                    # only the guide's standard calls, marked auto


def test_missing_crop_gives_empty_value():
    c = {**CLAIMS[3], "params": {"crop": "Saffron", "season": "Kharif"}}
    ev = investigate(c, make_fake_llm())
    change = [e for e in ev if e["tool"] == "crop_area_change"][0]
    assert change["value"] is None


def test_repeated_call_not_run_twice():
    call = {"id": "a", "name": "compare_periods",
            "arguments": {"measure": "seasonal_rainfall", "old": [1981, 2010], "recent": [2011, 2025]}}

    def twice(agent, msgs, tools):
        if sum(m["role"] == "tool" for m in msgs) >= 2:
            return {"content": "done"}
        return {"tool_calls": [dict(call, id=f"t{len(msgs)}")]}
    ev = investigate(CLAIMS[0], FakeLLM(twice))
    assert len(ev) == 1  # the second identical call reused c1


def test_only_relevant_tools_offered_and_extra_args_dropped():
    seen = {}

    def spy(agent, msgs, tools):
        seen["tools"] = [t["function"]["name"] for t in tools]
        if any(m["role"] == "tool" for m in msgs):
            return {"content": "done"}
        return {"tool_calls": [
            {"id": "a", "name": "deficient_years", "arguments": {}},
            {"id": "b", "name": "top_crops", "arguments": {"first_year": 2020, "last_year": 2022,
                                                           "season": "Kharif", "census_code_2011": 1, "crop": "x"}}]}
    ev = investigate(CLAIMS[3], FakeLLM(spy))  # a normal_crop claim
    assert set(seen["tools"]) == {"top_crops", "crop_area_change", "crop_trend"}
    assert [e["tool"] for e in ev] == ["top_crops"]  # deficient_years refused
    assert set(ev[0]["args"]) == {"first_year", "last_year", "season", "code"}
