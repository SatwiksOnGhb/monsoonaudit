"""A verdict may be reused only when every input the decision rule reads is the same."""
from src.agents.contracts import check_key


def claim(claim_type, **params):
    return {"claim_id": "x", "claim_type": claim_type, "params": params}


def test_rainfall_mm_and_rainy_days_are_different_checks():
    a = claim("rainfall_normal", period="ne_monsoon", metric="rainfall_mm", value=129.0)
    assert check_key(a) != check_key(claim("rainfall_normal", period="ne_monsoon", metric="rainy_days", value=4.1))
    assert check_key(a) != check_key(claim("rainfall_normal", period="ne_monsoon", metric="rainfall_mm", value=80.0))
    assert check_key(a) == check_key(dict(a, claim_id="y"))


def test_onset_week_and_sowing_season_matter():
    assert check_key(claim("onset_normal", onset_month=6, onset_week_of_month=1)) != check_key(
        claim("onset_normal", onset_month=7, onset_week_of_month=1))
    w = {"start_date": "01-06", "end_date": "15-07"}
    assert check_key(claim("sowing_window", season="Kharif", **w)) != check_key(claim("sowing_window", season="Rabi", **w))
    assert check_key(claim("sowing_window", season="Kharif", crop="a", **w)) == check_key(
        claim("sowing_window", season="Kharif", crop="b", **w))
