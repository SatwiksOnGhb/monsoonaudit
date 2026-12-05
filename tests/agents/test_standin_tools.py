"""Stand-in tools on Person 1's real pilot export (data/person1_pilot). Skipped if the data is absent."""
import os
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/person1_pilot/daily_rainfall.csv"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="pilot data not present")

os.environ["AGENT_STANDIN_DATA"] = str(ROOT / "data/person1_pilot")
os.environ["AGENT_CROSSWALK"] = str(ROOT / "data/district_crosswalk.csv")

from src.agents import standin_tools as T  # noqa: E402

PILOT = [578, 566, 579, 568, 571]


def call(name, **a):
    return T.call(name, {"code": a.pop("code", 578), **a})


def test_all_pilots_have_rain_and_crops():
    for c in PILOT:
        assert call("seasonal_rainfall", code=c, first_year=2016, last_year=2025)["value"]["mean"] > 100
        assert call("top_crops", code=c, first_year=2020, last_year=2022, season="Kharif")["value"]["ranking"]


def test_shivamogga_wetter_than_chitradurga():
    wet = call("seasonal_rainfall", code=568, first_year=2016, last_year=2025)["value"]["mean"]
    dry = call("seasonal_rainfall", code=566, first_year=2016, last_year=2025)["value"]["mean"]
    assert wet > 3 * dry


def test_output_format():
    o = call("annual_rainfall", first_year=2016, last_year=2025)
    assert set(o) >= {"tool", "census_code_2011", "args", "value", "units", "years", "source"}
    assert "temporary" in o["source"]


def test_old_period_missing_gives_none_with_note():
    o = call("compare_periods", measure="seasonal_rainfall", old=[1981, 2010], recent=[2011, 2025])
    assert o["value"] is None and "not enough years" in o["note"]
    assert call("deficient_years")["value"] is None
    assert call("drought_shift", crop="Ragi", season="Kharif")["value"] is None


def test_compare_periods_needs_10_old_years():
    # Person 1's pilot export has 2016-2025 only: 5 old years is below the rules' minimum of 10
    o = call("compare_periods", measure="seasonal_rainfall", old=[2016, 2020], recent=[2021, 2025])
    assert o["value"] is None and "need 10 old" in o["note"]


def test_crop_aliases_and_unknown_crop():
    assert call("crop_trend", crop="Paddy", season="Total")["value"]["crop"] == "Rice"
    assert call("crop_area_change", crop="Finger millet", season="Kharif")["value"]["crop"] == "Ragi"
    assert call("crop_area_change", crop="Saffron", season="Kharif")["value"] is None


def test_processed_duplicates_removed():
    names = [r["crop"] for r in call("top_crops", code=568, first_year=2020, last_year=2022, season="Total")["value"]["ranking"]]
    assert not any("Processed" in n or "Raw" in n for n in names)


def test_total_rule_never_double_counts():
    tbl = T._crop_table(578, "Total")
    assert tbl[2020]["Maize"] == 38045.0  # the Total row, not Total + seasons


def test_onset_definition_on_synthetic_rain():
    import datetime as dt
    rain = {dt.date(2001, 1, 1) + dt.timedelta(i): 0.0 for i in range(365)}
    for d in (dt.date(2001, 6, 10), dt.date(2001, 6, 11), dt.date(2001, 6, 12)):
        rain[d] = 8.0                      # 24 mm over 3 days
    # rules v2: onset = monsoon arrival, so a dry run afterwards does not matter
    assert T._onset(rain, 2001) == dt.date(2001, 6, 10)
    T.ONSET_NEEDS_NO_DRY_SPELL = True     # the v1 definition is still available
    try:
        assert T._onset(rain, 2001) is None  # followed by a long dry run -> false onset under v1
    finally:
        T.ONSET_NEEDS_NO_DRY_SPELL = False
    rain[dt.date(2001, 6, 1)] = 25.0      # an earlier wet spell becomes the onset
    assert T._onset(rain, 2001) == dt.date(2001, 5, 31) or T._onset(rain, 2001) == dt.date(2001, 6, 1)
    rain[dt.date(2001, 6, 1)] = 0.0
    for i in range(13, 60, 3):
        rain[dt.date(2001, 6, i if i <= 30 else 30)] = 5.0
    for i in range(1, 31, 3):
        rain[dt.date(2001, 7, i)] = 5.0
    assert T._onset(rain, 2001) == dt.date(2001, 6, 10)


def test_stats_match_scipy():
    scipy = pytest.importorskip("scipy.stats")
    rnd = random.Random(1)
    a = [rnd.gauss(700, 80) for _ in range(30)]
    b = [rnd.gauss(620, 80) for _ in range(15)]
    ref = scipy.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=False).pvalue
    assert abs(T.mann_whitney_p(a, b) - ref) < 0.002
    ys = list(range(1997, 2023))
    xs = [1000 - 20 * (y - 1997) + rnd.gauss(0, 30) for y in ys]
    assert -25 < T.sen_slope(ys, xs) < -15
    p, trend = T.mann_kendall(xs)
    assert p < 0.01 and trend == "decreasing"


def test_full_run_on_real_pilot_data(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_TOOLS", "standin")
    from src.agents.run import main
    import json
    claims = ROOT / "data/processed/claims_test/578.jsonl"
    assert main(["--stage", "pilot", "--districts", "578", "--claims-file", str(claims),
                 "--fake-llm", "--out", str(tmp_path)]) == 0
    vs = [json.loads(l) for l in (tmp_path / "pilot/578/verdicts_agents.jsonl").read_text().splitlines()]
    assert len(vs) == 13 and not any(v["verifier"] in ("error", "disputed") for v in vs)
    lab = {v["claim_id"]: v["label"] for v in vs}
    assert lab["578-001"] == "not_enough_evidence"   # no 1981-2010 rainfall
    assert lab["578-007"] == "contradicted"          # ragi area fell >50%
    assert lab["578-004"] == "supported"             # maize still top


def test_top_crops_ties_ranked_the_same_under_any_hash_seed(tmp_path):
    """Crops with the same area (Ginger / Dry Ginger in Mysore) must rank in the same order in every
    process. A flipped rank 10/11 flips the 'top 10' rule. Uses data/p2_karnataka if present."""
    import subprocess, sys
    data = ROOT / "data/p2_karnataka"
    if not data.exists():
        pytest.skip("Karnataka data not built")
    code = ("import sys,json,os; sys.path.insert(0,'.');"
            "from src.agents import standin_tools as T;"
            "o=T.call('top_crops',{'code':577,'first_year':2020,'last_year':2022,'season':'Total'},"
            "data_dir='data/p2_karnataka');"
            "print(json.dumps([r['crop'] for r in o['value']['ranking']]))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                           env={**os.environ, "PYTHONHASHSEED": str(i), "AGENT_TOOLS": "p2"}).stdout
            for i in range(4)}
    assert len(outs) == 1 and "Ginger" in next(iter(outs))
