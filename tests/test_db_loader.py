"""Loader parsing tests (no database, no psycopg2 needed for the parse functions)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "db"))
import load  # noqa: E402

CROSSWALK = """state,crop_district,crop_district_code,map_district_2011,census_code_2011,plan_district,relation,series_group,note
Karnataka,Belagavi,527,Belgaum,555,Belgaum,renamed,Belgaum,
Karnataka,Bengaluru Urban,531,Bangalore,572,,renamed,Bangalore,no plan
Maharashtra,Thane,497,Thane,517,Thane; Palghar,same,Thane,
Maharashtra,Palghar,665,Thane,517,Thane; Palghar,split,Thane,formed 2014
"""
DISTRICTS = ["Belagavi", "Thane", "Palghar"]  # names as in P1's districts table


def write_jsonl(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_norm_ignores_case_spaces_and_underscores():
    assert load.norm("Dakshina_Kannada") == load.norm("dakshina kannada") == "dakshinakannada"


def test_alias_matches_names_and_keeps_unmatched_rows(tmp_path):
    cw = tmp_path / "cw.csv"
    cw.write_text(CROSSWALK, encoding="utf-8")
    rows = load.build_alias(cw, DISTRICTS)
    by = {(r["crop_district"]): r for r in rows}
    assert by["Belagavi"]["district_name"] == "Belagavi"
    assert by["Bengaluru Urban"]["district_name"] is None          # no geometry of its own
    assert by["Palghar"]["district_name"] == "Palghar" and by["Thane"]["district_name"] == "Thane"


def test_canonical_name_prefers_same_over_split(tmp_path):
    cw = tmp_path / "cw.csv"
    cw.write_text(CROSSWALK, encoding="utf-8")
    names = load.canonical_names(load.build_alias(cw, DISTRICTS))
    assert names[517] == "Thane" and names[555] == "Belagavi" and 572 not in names


def claim(cid, stmt, value, code=555, ctype="rainfall_normal"):
    return {"claim_id": cid, "plan_id": "Karnataka/Belgaum", "state": "Karnataka", "census_code_2011": code, "claim_type": ctype,
            "statement": stmt, "value": value, "page": 1, "check_status": "checkable", "rule_type": ctype}


def test_planted_claims_found_by_comparing_twins(tmp_path):
    real = [claim("K#1", "rain is 100 mm", 100), claim("K#2", "rain is 200 mm", 200), claim("K#3", "onset", None, ctype="monsoon_onset")]
    planted = [claim("K#1", "rain is 160 mm", 160), claim("K#2", "rain is 200 mm", 200), claim("K#3", "onset", None, ctype="monsoon_onset")]
    write_jsonl(tmp_path / "claims" / "555.jsonl", real)
    write_jsonl(tmp_path / "claims_planted" / "555.jsonl", planted)
    rows, pl = load.parse_claims(tmp_path, {555: "Belagavi"})
    assert len(rows) == 6 and {r[1] for r in rows} == {"real", "planted"}
    assert [p[0] for p in pl] == ["K#1"] and pl[0][3] == "rainfall figure" and pl[0][4] == "contradicted"
    assert all(r[5] == "Belagavi" for r in rows)


def test_state_filter_skips_other_states(tmp_path):
    write_jsonl(tmp_path / "claims" / "555.jsonl", [claim("K#1", "x", 1)])
    write_jsonl(tmp_path / "claims_planted" / "555.jsonl", [claim("K#1", "x", 1)])
    assert load.parse_claims(tmp_path, {}, {"Rajasthan"})[0] == []


def verdict(cid, label, verifier="passed", rules=None, **kw):
    rc = [{"round": 1, "judge": label, "rules": rules or label, "why": "w"}]
    return {"claim_id": cid, "census_code_2011": 555, "label": label, "verifier": verifier, "rule_checks": rc, **kw}


def test_code_final_only_changes_disputed_verdicts():
    assert load.code_final(verdict("a", "not_enough_evidence", "disputed", rules="contradicted")) == "contradicted"
    assert load.code_final(verdict("a", "supported", "passed", rules="contradicted")) == "supported"
    assert load.code_final({"label": "supported", "verifier": "disputed"}) == "supported"  # no rule checks stored


def test_parse_run_skips_errors_and_reads_results_and_calls(tmp_path):
    root = tmp_path / "ka_normal"
    write_jsonl(root / "karnataka" / "555" / "verdicts_agents.jsonl",
                [verdict("K#1", "supported"), verdict("K#2", "supported", verifier="error")])
    write_jsonl(root / "karnataka" / "district_results.jsonl", [{"census_code_2011": "555", "n_claims": "2"}])
    (root / "karnataka" / "llm_log.csv").write_text("time,model\n2026-12-05 11:45:00,qwen3:14b\n", encoding="utf-8")
    v, res, calls = load.parse_run(root, "agents", planted=False)
    assert [x["claim_id"] for x in v] == ["K#1"] and len(res) == 1 and calls[0]["model"] == "qwen3:14b"


def test_run_kind_from_name():
    assert load.run_kind("ka_normal") == ("agents", False, True)
    assert load.run_kind("ka_planted") == ("agents_planted", True, True)
    assert load.run_kind("ka_noverifier") == ("agents_noverifier", False, False)


def test_eval_code_final_groups_crop_variants(tmp_path):
    f = tmp_path / "v.jsonl"
    write_jsonl(f, [{**verdict("a~Maize", "supported"), "eval_id": "E1"}, {**verdict("a~Ragi", "contradicted"), "eval_id": "E1"},
                    {**verdict("b", "not_enough_evidence", "disputed", rules="contradicted"), "eval_id": "E2"}])
    assert load.eval_code_final(f) == {"E1": "contradicted", "E2": "contradicted"}


def test_verdict_row_splits_crop_variant():
    pytest.importorskip("psycopg2")
    row = load.verdict_row(7, verdict("Karnataka/Belgaum#p15#r155~Sunflower", "supported"), "real")
    assert row[1] == "Karnataka/Belgaum#p15#r155" and row[2] == "Sunflower" and row[0] == 7
