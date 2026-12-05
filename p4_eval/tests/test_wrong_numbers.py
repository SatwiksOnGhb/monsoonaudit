from p4_eval.single_llm import parse_reply
from p4_eval.wrong_numbers import bad_numbers, row


def test_only_unsupported_numbers_are_counted():
    claim = {"claim_id": "x", "claim_type": "rainfall_normal", "text": "Normal rainfall 700 mm", "params": {}}
    ev = [{"call_id": "c1", "value": {"old_mean": 612.4}, "args": {}}]
    assert bad_numbers("Plan 700 mm, data 612.4 mm [k1_c1].", [claim], ev, "rules say 20%") == []
    assert bad_numbers("Data shows 999 mm [c1].", [claim], ev, "rules say 20%") == [999.0]
    assert row("E4_full", {"E1": 2, "E2": 0})["wrong_per_100_claims"] == 100.0


def test_e2_keeps_the_explanation():
    out = parse_reply('{"label":"supported","cited_ids":["c1"],"explanation":"612 mm"}', {"c1"})
    assert out["explanation"] == "612 mm"
