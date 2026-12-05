"""AGENT_TOOLS=p2: the 11 tools on Person 2's pipeline data (data/p2_pilot, built by build_p2_data)."""
import json
import os
from pathlib import Path

import pytest

DATA = Path("data/p2_pilot/daily_rainfall.csv")
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="run python -m src.agents.build_p2_data first")


@pytest.fixture(autouse=True)
def p2_env(monkeypatch):
    monkeypatch.setenv("AGENT_TOOLS", "p2")


def call(name, **a):
    from src.agents import adapters
    return adapters.call_tool(name, a)


def test_rainfall_matches_person2_precomputed():
    p2 = json.loads(Path("data/p2/precomputed/pilot_evidence.json").read_text())["districts"]
    for code in (578, 566, 579, 568, 571):
        v = call("compare_periods", measure="seasonal_rainfall", old=[1981, 2010], recent=[2011, 2025], code=code)["value"]
        r = p2[str(code)]["rainfall_normal"]
        assert abs(v["old_mean"] - r["old_mean_mm"]) <= 0.2 and abs(v["recent_mean"] - r["recent_mean_mm"]) <= 0.2
        assert abs(v["p_value"] - r["p_value"]) < 1e-3
        assert abs(v["p_adj"] - r["p_adj"]) < 1e-3  # same Benjamini-Hochberg correction as Person 2


def test_onset_uses_median_shift_like_person2():
    p2 = json.loads(Path("data/p2/precomputed/pilot_evidence.json").read_text())["districts"]["579"]["onset_normal"]
    v = call("compare_periods", measure="onset_day", old=[1981, 2010], recent=[2011, 2025], code=579)["value"]
    assert v["old_median"] == p2["old_median_doy"] and v["recent_median"] == p2["recent_median_doy"]
    assert v["change"] == p2["signed_shift_days"]


def test_drought_shift_now_has_a_value():
    v = call("drought_shift", crop="Ragi", season="Kharif", code=578)["value"]
    assert v["shift_pp"] > 0 and v["deficient_years"]


def test_person2_crop_names_used():
    assert call("crop_area_change", crop="Paddy", season="Kharif", code=578)["value"]["crop"] == "Rice"
    assert call("crop_area_change", crop="Finger millet", season="Kharif", code=578)["value"]["crop"] == "Ragi"


def test_source_says_person2():
    assert "P2" in call("deficient_years", code=578)["source"]




def test_state_level_crop_rules():
    # Mango: Karnataka's crop data stops in 2003-04 -> missing data
    assert "missing data" in call("crop_area_change", crop="Mango", season="Kharif", code=571)["note"]
    # Moth: never in Karnataka's data after 2010 -> missing data
    assert "missing data" in call("crop_area_change", crop="Moth", season="Kharif", code=566)["note"]
    # Field bean (Peas & Beans): the state grows it after 2010, Shimoga has no 2020-2022 rows -> a fall to zero
    v = call("crop_area_change", crop="Field bean", season="Kharif", code=568)["value"]
    assert v["recent_mean_ha"] == 0.0 and v["change_pct"] == -100.0
