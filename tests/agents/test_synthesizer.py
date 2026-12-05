import json
import os
from pathlib import Path

os.environ["AGENT_TOOLS"] = "mock"

from src.agents import adapters  # noqa: E402
from src.agents.contracts import CONTRADICTED, NEE, SUPPORTED, load_rules  # noqa: E402
from src.agents.fake_llm import make_fake_llm  # noqa: E402
from src.agents.llm_client import FakeLLM  # noqa: E402
from src.agents.pipeline import check_claim  # noqa: E402
from src.agents.synthesizer import draft_update, facts_for, score, synthesize  # noqa: E402

CLAIMS = {c["claim_id"]: c for c in map(json.loads, (Path(__file__).parent / "claims_mock.jsonl").read_text().splitlines())}
RULES = load_rules()
L = adapters.out_label


def V(s, c, n):
    return [{"label": L(SUPPORTED)}] * s + [{"label": L(CONTRADICTED)}] * c + [{"label": L(NEE)}] * n


def verdict(cid):
    return check_claim(CLAIMS[cid], make_fake_llm(), RULES, "agents").model_dump()


# ---------- score (pure code) ----------
def test_freshness_formula():
    assert score(V(6, 2, 0))["freshness_score"] == 75.0
    assert score(V(0, 5, 0))["freshness_score"] == 0.0


def test_confidence_bands():
    assert score(V(9, 0, 1))["confidence"] == "high"      # 10% NEE
    assert score(V(8, 0, 2))["confidence"] == "medium"    # 20%
    assert score(V(6, 0, 4))["confidence"] == "medium"    # 40%
    assert score(V(5, 0, 5))["confidence"] == "low"       # 50%


def test_under_five_decided_gets_no_score():
    s = score(V(3, 1, 6))
    assert s["freshness_score"] is None and s["confidence"] is None
    assert (s["n_claims"], s["supported"], s["contradicted"], s["not_enough_evidence"]) == (10, 3, 1, 6)


# ---------- facts (code) ----------
def test_facts_have_right_units():
    vals, desc = facts_for(verdict("9001-001"))
    joined = " | ".join(f"{desc[k]} = {vals[k]}" for k in desc)
    assert "change" in joined and "-20.5%" in joined
    assert "mm%" not in joined and "-20.5 mm" not in joined
    assert vals["YEARS"] == "1981-2025"


# ---------- drafts ----------
def test_placeholders_filled_by_code():
    llm = FakeLLM(lambda a, m, t: {"content": "The plan says {PLAN}. Data for {YEARS} shows a change of {F3}. "
                                              "Suggested update: use the lower rainfall figure."})
    note = draft_update(CLAIMS["9001-001"], verdict("9001-001"), llm)
    assert "{" not in note and "1981-2025" in note and "700 mm" in note


def test_llm_never_sees_digits():
    seen = {}

    def spy(agent, msgs, tools):
        seen["user"] = msgs[1]["content"]
        return {"content": "The plan says {PLAN}. Suggested update: revise."}
    draft_update(CLAIMS["9001-001"], verdict("9001-001"), FakeLLM(spy))
    assert not any(ch.isdigit() for ch in seen["user"].split('"placeholders"')[0])


def test_typed_digits_rejected():
    llm = FakeLLM(lambda a, m, t: {"content": "The plan says {PLAN}. Rain fell 45% since 2011."})
    note = draft_update(CLAIMS["9001-001"], verdict("9001-001"), llm)
    assert "45%" not in note and note.startswith("The plan says")


def test_unknown_placeholder_rejected():
    llm = FakeLLM(lambda a, m, t: {"content": "The plan says {PLAN}. Data shows {F99}."})
    note = draft_update(CLAIMS["9001-001"], verdict("9001-001"), llm)
    assert "F99" not in note and "{" not in note


def test_drafts_only_for_contradicted():
    vs = [verdict(c) for c in ("9001-001", "9001-004", "9001-005")]  # C, S, C
    res = synthesize(CLAIMS, vs, make_fake_llm(), "mock", "agents", 9001)
    assert [d["claim_id"] for d in res["draft_updates"]] == ["9001-001", "9001-005"]
    assert res["supported"] == 1 and res["contradicted"] == 2


def test_llm_error_does_not_stop_district():
    def boom(agent, msgs, tools):
        raise RuntimeError("rate limit")
    res = synthesize(CLAIMS, [verdict("9001-001")], FakeLLM(boom), "mock", "agents", 9001)
    assert res["draft_updates"][0]["update"] is None and "rate limit" in res["draft_updates"][0]["error"]
