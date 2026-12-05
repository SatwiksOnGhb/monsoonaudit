import json
import os
from pathlib import Path

import pytest

os.environ["AGENT_TOOLS"] = "mock"

from src.agents import adapters  # noqa: E402
from src.agents.contracts import CONTRADICTED, NEE, SUPPORTED, JudgeOutput, load_rules  # noqa: E402
from src.agents.fake_llm import make_fake_llm  # noqa: E402
from src.agents.investigator import investigate  # noqa: E402
from src.agents.pipeline import check_claim  # noqa: E402
from src.agents.run import main  # noqa: E402
from src.agents.synthesizer import score  # noqa: E402
from src.agents.verifier import code_check  # noqa: E402

CLAIMS_FILE = Path(__file__).parent / "claims_mock.jsonl"
CLAIMS = {c["claim_id"]: c for c in map(json.loads, CLAIMS_FILE.read_text().splitlines())}
RULES = load_rules()

# What the rules give on the mock data (9001 rain fell 20%; onset 9 days later; jowar area fell 70%).
EXPECTED = {"9001-001": CONTRADICTED, "9001-002": CONTRADICTED, "9001-003": CONTRADICTED,
            "9001-004": SUPPORTED, "9001-005": CONTRADICTED, "9001-006": SUPPORTED,
            "9001-007": CONTRADICTED, "9001-008": SUPPORTED, "9001-009": CONTRADICTED,
            "9001-010": SUPPORTED}


def test_investigator_fills_code_and_ids():
    ev = investigate(CLAIMS["9001-004"], make_fake_llm())
    assert [e["call_id"] for e in ev] == ["c1", "c2"]
    assert all(e["args"]["code"] == 9001 for e in ev)


@pytest.mark.parametrize("cid", sorted(EXPECTED))
def test_full_loop_labels(cid):
    v = check_claim(CLAIMS[cid], make_fake_llm(), RULES, "agents")
    assert v.label == adapters.out_label(EXPECTED[cid])
    assert v.verifier == "passed" and v.rounds == 1


def test_wrong_number_is_caught():
    claim = CLAIMS["9001-001"]
    ev = investigate(claim, make_fake_llm())
    bad = JudgeOutput(label=CONTRADICTED, explanation="Monsoon rain fell by 37.4% [c1].", cited_call_ids=["c1"])
    ok, reason = code_check(claim, bad, ev)
    assert not ok and "37.4" in reason
    good = JudgeOutput(label=CONTRADICTED, explanation="Monsoon rain fell by 20.0% [c1].", cited_call_ids=["c1"])
    assert code_check(claim, good, ev)[0]


def test_wrong_number_in_loop_ends_disputed():
    def inject(claim, ev, out):
        d = json.loads(out)
        d["explanation"] = "Rain changed by 99.9% [c1]."
        return json.dumps(d)
    v = check_claim(CLAIMS["9001-001"], make_fake_llm({"judge": inject}), RULES, "agents")
    assert v.verifier == "disputed" and v.rounds == 3
    assert v.label == adapters.out_label(NEE)


def test_wrong_label_caught_by_rule_check():
    def flip(claim, ev, out):
        d = json.loads(out)
        d["label"] = SUPPORTED if d["label"] == CONTRADICTED else d["label"]
        return json.dumps(d)
    v = check_claim(CLAIMS["9001-005"], make_fake_llm({"judge": flip}), RULES, "agents")
    assert v.verifier == "disputed"


def test_no_verifier_keeps_judge_label():
    def flip(claim, ev, out):
        d = json.loads(out)
        d["label"] = SUPPORTED
        return json.dumps(d)
    v = check_claim(CLAIMS["9001-005"], make_fake_llm({"judge": flip}), RULES, "agents_noverifier",
                    use_verifier=False)
    assert v.label == adapters.out_label(SUPPORTED) and v.verifier == "skipped"


def test_missing_data_gives_nee():
    claim = {**CLAIMS["9001-004"], "census_code_2011": 1234, "claim_id": "1234-001"}
    v = check_claim(claim, make_fake_llm(), RULES, "agents")
    assert v.label == adapters.out_label(NEE)


def test_score_formula():
    L = adapters.out_label
    vs = [{"label": L(SUPPORTED)}] * 6 + [{"label": L(CONTRADICTED)}] * 2 + [{"label": L(NEE)}] * 2
    s = score(vs)
    assert s["freshness_score"] == 75.0 and s["confidence"] == "medium"
    assert score([{"label": L(SUPPORTED)}] * 4)["freshness_score"] is None


def _run(tmp, *extra):
    main(["--stage", "mock", "--districts", "9001", "--claims-file", str(CLAIMS_FILE),
          "--fake-llm", "--out", str(tmp), *extra])


def test_runner_outputs_and_drafts(tmp_path):
    _run(tmp_path)
    vs = [json.loads(l) for l in (tmp_path / "mock/9001/verdicts_agents.jsonl").read_text().splitlines()]
    assert len(vs) == 10
    res = [json.loads(l) for l in (tmp_path / "mock/district_results.jsonl").read_text().splitlines()]
    assert res[0]["freshness_score"] == 40.0  # 4 supported, 6 contradicted
    assert len(res[0]["draft_updates"]) == 6
    assert all(d["update"].startswith("The plan says") for d in res[0]["draft_updates"])
    assert (tmp_path / "mock/llm_log.csv").exists()


def test_resume_skips_done_claims(tmp_path):
    _run(tmp_path, "--max-claims", "4")
    log = tmp_path / "mock/llm_log.csv"
    before = len(log.read_text().splitlines())
    _run(tmp_path, "--resume")
    vs = (tmp_path / "mock/9001/verdicts_agents.jsonl").read_text().splitlines()
    assert len(vs) == 10
    ids = [json.loads(l)["claim_id"] for l in vs]
    assert len(set(ids)) == 10
    rows = log.read_text().splitlines()[before:]
    rechecked = [r for r in rows if ",9001-001," in r and (",investigator," in r or ",judge," in r or ",verifier," in r)]
    assert not rechecked  # finished claim was not re-checked (only the district summary is redrafted)
    assert any(",9001-005," in r and ",investigator," in r for r in rows)  # unfinished claims were run


def test_synth_rejects_typed_digits(tmp_path):
    from src.agents.llm_client import FakeLLM
    from src.agents.synthesizer import draft_update
    v = check_claim(CLAIMS["9001-001"], make_fake_llm(), RULES, "agents").model_dump()
    llm = FakeLLM(lambda a, m, t: {"content": "The plan says {PLAN}. Rain fell 45% since 2011."})
    note = draft_update(CLAIMS["9001-001"], v, llm)
    assert "45%" not in note and note.startswith("The plan says")
