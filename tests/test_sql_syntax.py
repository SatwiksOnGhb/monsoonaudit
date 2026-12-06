"""All db/schema/*.sql files parse as PostgreSQL (syntax only; semantics need a real database, see db/README.md)."""
from pathlib import Path

import pytest

pglast = pytest.importorskip("pglast")
SCHEMA = Path(__file__).resolve().parents[1] / "db" / "schema"
FILES = sorted(SCHEMA.glob("*.sql"))


def test_schema_files_exist_in_order():
    assert [f.name[:2] for f in FILES] == ["00", "01", "02", "03", "04", "05", "06", "07", "08"]


@pytest.mark.parametrize("f", FILES, ids=lambda f: f.name)
def test_parses(f):
    assert pglast.parse_sql(f.read_text(encoding="utf-8"))


def test_expected_objects_are_defined():
    sql = "\n".join(f.read_text(encoding="utf-8") for f in FILES)
    for t in ("districts", "crop_records", "daily_rainfall", "daily_temperature", "annual_climate_indicators",
              "rainfall_xagg_grid_cells", "baseline_plans", "district_alias", "claim", "planted_error", "run", "verdict", "evidence",
              "district_result", "draft_update", "llm_call", "eval_item", "answer_key", "eval_prediction",
              "karnataka_label_item", "karnataka_label_score", "karnataka_label_by_type",
              "sowing_window_compat", "sowing_window_rq2",
              "phase3_score", "phase3_curve", "phase3_stability", "phase3_pairwise"):
        assert f"TABLE IF NOT EXISTS {t} " in sql or f"TABLE IF NOT EXISTS {t}\n" in sql, t
    for v in ("v_district_map", "v_claim_detail", "v_run_summary", "v_planted_catch", "v_eval_accuracy", "v_verifier_effect", "v_sowing_district"):
        assert f"VIEW {v} " in sql, v
    assert "FUNCTION compare_runs" in sql
