"""Extension: feasibility check of delayed-monsoon crop switches (code only).

Inputs
  switches.csv  (from the agents' extraction)
      switch_id, district_code, normal_crop, alt_crop, delay_weeks, page, quote
  season.csv    (from P1)
      district_code, year, onset_date, cessation_date   (ISO dates)
  durations.csv (crop -> typical duration in days; cite the source in the paper)
      crop, duration_days
  crop_area.csv (recent district crop data)
      district_code, crop, year, area_ha

Outputs, per switch:
  season_fit_recent  share of 2011-2025 years where the rain-supported days left
                     after the delay >= the alternative crop's duration
  still_grown        alt crop has area > 0 in the district in any of the last 5 years
This is a FEASIBILITY check, not a claim about the best crop.
"""
from __future__ import annotations

import pandas as pd


def days_left_after_delay(season: pd.DataFrame, delay_weeks: int, normal_onset_doy: int) -> pd.Series:
    """Rain-supported days remaining if sowing happens at normal onset + delay."""
    sow_doy = normal_onset_doy + 7 * delay_weeks
    cess = pd.to_datetime(season["cessation_date"]).dt.dayofyear
    return (cess - sow_doy).clip(lower=0)


def check(switches, season, durations, crop_area, normal_onset_doy: dict,
          recent=(2011, 2025), last_n_years=5) -> pd.DataFrame:
    dur = durations.set_index("crop")["duration_days"]
    s = season[(season["year"] >= recent[0]) & (season["year"] <= recent[1])]
    latest = crop_area["year"].max()
    recent_area = crop_area[crop_area["year"] > latest - last_n_years]
    grown = set(map(tuple, recent_area[recent_area["area_ha"] > 0][["district_code", "crop"]].values))
    rows = []
    for r in switches.to_dict("records"):
        d = str(r["district_code"])
        alt = r["alt_crop"]
        out = {"switch_id": r["switch_id"], "district_code": d, "alt_crop": alt,
               "delay_weeks": r["delay_weeks"]}
        sd = s[s["district_code"].astype(str) == d]
        if alt not in dur.index or d not in normal_onset_doy or sd.empty:
            out.update(season_fit_recent=None, note="missing duration / onset / season data")
        else:
            left = days_left_after_delay(sd, int(r["delay_weeks"]), normal_onset_doy[d])
            out["season_fit_recent"] = float((left >= dur[alt]).mean())
        out["still_grown"] = (d, alt) in grown
        rows.append(out)
    return pd.DataFrame(rows)
