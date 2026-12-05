"""P2 Evidence Calculation Tools.

Implements the official decision rules defined in decision_rules.md:
- check_rainfall_normal: 1981-2010 vs 2011-2025 rainfall change and significance
- check_onset_normal: median onset shift and significance
- check_normal_crop: recent window area rank and area fall percentage
- check_sowing_window: onset alignment with crop sowing window
- check_recommended_action: crop suitability and response to deficient rainfall years
"""

import calendar
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .crop_mapping import map_crop_name
from .data_retrieval import resolve_data_dir

logger = logging.getLogger("p2.tools")

# Minimum years with data in each period before a test is run (agreed with P4; change both together).
MIN_OLD_YEARS = 10   # decision rules v2
MIN_RECENT_YEARS = 5

# Product forms that repeat another crop's area ("Arcanut (Processed)", "Atcanut (Raw)", "Cashewnut Raw").
DUPLICATE_FORMS = r"\(processed\)|\(raw\)|\bprocessed\b|\braw\b"

# Canonical names the national mapper gives but the Karnataka crop data does not use.
DISTRICT_FALLBACKS = {"Korra": "Small Millets", "Lab-Lab": "Peas & Beans (Pulses)"}

# Plan seasons -> column prefix in district_rainfall_annual.csv.
SEASON_PREFIX = {"jjas": "jjas", "sw_monsoon": "jjas", "monsoon": "jjas", "annual": "annual",
                 "ne_monsoon": "ond", "ond": "ond", "summer": "mam", "mam": "mam", "winter": "jf", "jf": "jf"}

# Decision rules v2: the plan's own figure is also checked.
PLAN_PCT, PLAN_MM, PLAN_DAYS, PLAN_ONSET_DAYS = 20.0, 10.0, 2.0, 14.0


def rain_column(period: str = "jjas", metric: str = "rainfall_mm") -> str:
    """Column for a plan season and metric ('rainfall_mm' or 'rainy_days')."""
    prefix = SEASON_PREFIX.get(str(period).lower(), str(period).lower())
    return f"{prefix}_rainy_days" if metric == "rainy_days" else f"{prefix}_rainfall_mm"


def plan_rain_check(plan_value: Optional[float], old_mean: float, metric: str = "rainfall_mm"):
    """(label, rationale) for the plan's figure vs the 1981-2010 mean, or (None, '') if no plan figure."""
    if plan_value is None or not old_mean:
        return None, ""
    gap = abs(float(plan_value) - old_mean)
    pct = 100.0 * gap / old_mean
    floor = PLAN_DAYS if metric == "rainy_days" else PLAN_MM
    if pct >= PLAN_PCT and gap >= floor:
        return "contradicted", f"Plan figure {plan_value:g} is {pct:.1f}% from the 1981-2010 mean {old_mean:.1f}."
    return "supported", f"Plan figure {plan_value:g} is within {PLAN_PCT:g}% (or {floor:g}) of the 1981-2010 mean {old_mean:.1f}."


def plan_onset_check(plan_week: Optional[Tuple[int, int]], old_median: float):
    """(label, rationale) for the plan's onset week (first_doy, last_doy) vs the 1981-2010 median onset."""
    if not plan_week or old_median is None:
        return None, ""
    s, e = plan_week
    gap = 0.0 if s <= old_median <= e else (s - old_median if old_median < s else old_median - e)
    if gap > PLAN_ONSET_DAYS:
        return "contradicted", f"Plan onset week (day {s}-{e}) is {gap:.1f} days from the 1981-2010 median onset (day {old_median:.1f})."
    return "supported", f"Plan onset week (day {s}-{e}) is within {PLAN_ONSET_DAYS:g} days of the 1981-2010 median onset (day {old_median:.1f})."


def combine(plan: Tuple[Optional[str], str], change: Tuple[str, str]) -> Tuple[str, str]:
    """Rules v2: contradicted if either check fails; supported only if every check present passes."""
    (pl, pw), (cl, cw) = plan, change
    if "contradicted" in (pl, cl):
        return "contradicted", pw if pl == "contradicted" else cw
    if pl in ("supported", None) and cl == "supported":
        return "supported", " ".join(x for x in (pw, cw) if x)
    return "not_enough_evidence", cw

# Approximate day of year for (month, week) where week is 1 to 4
MONTH_STARTS_NON_LEAP = [0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]


def month_week_to_doy(month: int, week: int, is_end: bool = False) -> int:
    """Convert a (month, week) pair to approximate day of year.
    Week 1: days 1-7 (mid=4)
    Week 2: days 8-14 (mid=11)
    Week 3: days 15-21 (mid=18)
    Week 4: days 22-end of month (mid=26)
    """
    if month < 1 or month > 12:
        return 151  # Default to June 1
    m_base = MONTH_STARTS_NON_LEAP[month]
    w = max(1, min(4, week or 1))
    if not is_end:
        day_offset = (w - 1) * 7 + 1
    else:  # week 4 runs to the month's last day
        last = calendar.monthrange(2001, month)[1]
        day_offset = last if w >= 4 else w * 7
    return m_base + day_offset


def _load_data_if_needed(crop_df: Optional[pd.DataFrame] = None,
                         rain_df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Helper to lazily load preprocessed tables if not supplied."""
    base = resolve_data_dir()
    if crop_df is None:
        p = base / "processed" / "clean_crops.csv"
        crop_df = pd.read_csv(p) if p.exists() else pd.DataFrame()
    if rain_df is None:
        p = base / "processed" / "district_rainfall_annual.csv"
        rain_df = pd.read_csv(p) if p.exists() else pd.DataFrame()

    if not crop_df.empty:
        if "start_year" not in crop_df.columns and "year" in crop_df.columns:
            crop_df["start_year"] = crop_df["year"].apply(lambda y: int(str(y).split("-")[0]) if str(y).split("-")[0].isdigit() else None)
        if "standard_crop_name" not in crop_df.columns and "crop_name" in crop_df.columns:
            crop_df["standard_crop_name"] = crop_df["crop_name"].apply(lambda c: map_crop_name(str(c))[0])

    return crop_df, rain_df


def crop_area_table(d_crops: pd.DataFrame, season: Optional[str] = None) -> pd.DataFrame:
    """One area per (start_year, standard_crop_name) for one district.

    - Exact duplicate rows and processed/raw product forms are dropped.
    - season None/"Total": the crop's 'Total' row if it exists that year, else the sum of its seasons
      (never both: the raw file's Total row already equals the sum of the seasons).
    - season e.g. "Kharif": that season's rows; for Kharif, 'Whole Year' rows are used when a crop has
      no Kharif row that year (perennials such as coconut, arecanut, sugarcane).
    Missing areas stay NaN (never coerced to 0).
    """
    cols = ["start_year", "standard_crop_name", "area"]
    if d_crops.empty:
        return pd.DataFrame(columns=cols)
    d = d_crops.copy()
    if "season" not in d.columns:
        d["season"] = "Total"
    d["season_n"] = d["season"].astype(str).str.strip().str.lower()
    key = [c for c in ("start_year", "crop_name", "season_n", "area") if c in d.columns]
    d = d.drop_duplicates(subset=key)
    if "crop_name" in d.columns:
        d = d[~d["crop_name"].astype(str).str.contains(DUPLICATE_FORMS, case=False, regex=True)]
    d = d.dropna(subset=["standard_crop_name"])

    def _sum(x):
        return x.sum(min_count=1)

    want = None if season is None else str(season).strip().lower()
    if want in (None, "total", ""):
        tot = d[d["season_n"] == "total"].groupby(["start_year", "standard_crop_name"])["area"].agg(_sum)
        rest = d[d["season_n"] != "total"].groupby(["start_year", "standard_crop_name"])["area"].agg(_sum)
        out = tot.combine_first(rest)  # Total row wins when present
    else:
        own = d[d["season_n"] == want].groupby(["start_year", "standard_crop_name"])["area"].agg(_sum)
        if want == "kharif":
            whole = d[d["season_n"] == "whole year"].groupby(["start_year", "standard_crop_name"])["area"].agg(_sum)
            own = own.combine_first(whole)
        out = own
    return out.rename("area").reset_index()[cols]


def state_recent_crops(crop_df: pd.DataFrame, census_code: int) -> Optional[set]:
    """Crops with positive area anywhere in the district's state in 2010-11 to 2022-23 (rules v2:
    a crop with no data after 2010 in the state is missing data; one the state grows but the district
    doesn't is not grown there). None if the table has no state column."""
    if crop_df.empty or "state_name" not in crop_df.columns:
        return None
    st = crop_df.loc[crop_df["census_code_2011"] == census_code, "state_name"].dropna()
    if st.empty:
        return None
    s = crop_df[(crop_df["state_name"] == st.iloc[0]) & (crop_df["start_year"] >= 2010) & (crop_df["start_year"] <= 2022)
                & (crop_df["area"] > 0)]
    s = s[~s["crop_name"].astype(str).str.contains(DUPLICATE_FORMS, case=False, regex=True)]
    return set(s["standard_crop_name"].dropna())


def _reason(out: Dict[str, any]) -> Dict[str, any]:
    """reason (Person 3's expected_reason): plan_figure if the plan's own number is wrong,
    recent_data if what the data shows now contradicts the plan; None unless contradicted."""
    if out.get("label") != "contradicted":
        out["contradiction_reason"] = None
    elif out.get("plan_check") == "contradicted":
        out["contradiction_reason"] = "plan_figure"
    else:
        out["contradiction_reason"] = "recent_data"
    return out


def resolve_crop(std_crop: Optional[str], available) -> Optional[str]:
    """Map a canonical crop name onto the names this district's data actually uses."""
    if std_crop in available:
        return std_crop
    alt = DISTRICT_FALLBACKS.get(std_crop)
    return alt if alt in available else std_crop


def correct_pvalues(pvals: List[Optional[float]], method: str = "fdr_bh") -> List[Optional[float]]:
    """Correct p-values across districts. method: 'fdr_bh' (Benjamini-Hochberg) or 'holm'. None stays None."""
    idx = [i for i, p in enumerate(pvals) if p is not None and not pd.isna(p)]
    out: List[Optional[float]] = [None] * len(pvals)
    m = len(idx)
    if m == 0:
        return out
    order = sorted(idx, key=lambda i: pvals[i])
    if method == "holm":
        running = 0.0
        for k, i in enumerate(order):
            running = max(running, min(1.0, (m - k) * pvals[i]))
            out[i] = running
    else:
        running = 1.0
        for k in range(m - 1, -1, -1):
            i = order[k]
            running = min(running, pvals[i] * m / (k + 1))
            out[i] = min(1.0, running)
    return [None if v is None else round(float(v), 4) for v in out]


def _period_label(change: float, threshold: float, p: float, alpha: float, what: str, unit: str):
    if abs(change) < threshold:
        return "supported", f"{what} {change:+.1f}{unit} is under {threshold:g}{unit}."
    if p >= alpha:
        return "supported", f"{what} {change:+.1f}{unit} is not statistically significant (p={p:.4f})."
    return "contradicted", f"{what} {change:+.1f}{unit} is >= {threshold:g}{unit} AND significant (p={p:.4f} < {alpha})."


def apply_correction(results: List[Dict[str, any]], method: str = "fdr_bh", alpha: float = 0.05) -> List[Dict[str, any]]:
    """Add p_adj to rainfall/onset results from many districts and re-apply the rule with p_adj."""
    padj = correct_pvalues([r.get("p_value") for r in results], method)
    for r, pa in zip(results, padj):
        if pa is None:
            continue
        r["p_adj"], r["p_adj_method"] = pa, method
        if r.get("claim_type") == "onset_normal":
            change = _period_label(r["shift_days"], 7.0, pa, alpha, "Median onset shift", " days")
        else:
            change = _period_label(r["change_pct"], 10.0, pa, alpha, "Rainfall change", "%")
        r["label"], r["rationale"] = combine((r.get("plan_check"), r.get("plan_rationale", "")), change)
        _reason(r)
        r["is_significant"] = bool(pa < alpha)
    return results


# ---------------------------------------------------------
# 1. RAINFALL NORMAL TOOL
# ---------------------------------------------------------

def check_rainfall_normal(census_code: int,
                          rain_df: Optional[pd.DataFrame] = None,
                          alpha: float = 0.05,
                          period: str = "jjas",
                          metric: str = "rainfall_mm",
                          plan_value: Optional[float] = None) -> Dict[str, any]:
    """Check rainfall_normal claim rule:
    - supported: Recent vs old change under 10%, or not significant
    - contradicted: Change of 10% or more AND significant (p < 0.05)
    - otherwise: not_enough_evidence
    
    Periods: old 1981-2010, recent 2011-2025.
    Deficient year: June-September rain <= 80% of 1981-2010 mean.
    """
    _, rain_df = _load_data_if_needed(rain_df=rain_df)

    d_rain = rain_df[rain_df["census_code_2011"] == census_code]
    if d_rain.empty:
        return {
            "claim_type": "rainfall_normal",
            "census_code": census_code,
            "label": "not_enough_evidence",
            "rationale": "No rainfall records available for this district code."
        }

    col = rain_column(period, metric)
    if col not in d_rain.columns:
        return {
            "claim_type": "rainfall_normal",
            "census_code": census_code,
            "metric": col,
            "label": "not_enough_evidence",
            "rationale": f"Rainfall table has no '{col}' column (re-run preprocess_district_rainfall)."
        }
    old_series = d_rain[(d_rain["year"] >= 1981) & (d_rain["year"] <= 2010)][col].dropna()
    recent_series = d_rain[(d_rain["year"] >= 2011) & (d_rain["year"] <= 2025)][col].dropna()

    if len(old_series) < MIN_OLD_YEARS or len(recent_series) < MIN_RECENT_YEARS:
        return {
            "claim_type": "rainfall_normal",
            "census_code": census_code,
            "old_sample_size": len(old_series),
            "recent_sample_size": len(recent_series),
            "label": "not_enough_evidence",
            "rationale": f"Insufficient rainfall series (needs at least {MIN_OLD_YEARS} old and {MIN_RECENT_YEARS} recent years)."
        }

    old_mean = float(old_series.mean())
    recent_mean = float(recent_series.mean())

    if old_mean <= 0:
        return {
            "claim_type": "rainfall_normal",
            "census_code": census_code,
            "label": "not_enough_evidence",
            "rationale": "Invalid zero or negative baseline rainfall mean."
        }

    change_pct = ((recent_mean - old_mean) / old_mean) * 100.0

    # Non-parametric Mann-Whitney U test
    u_stat, p_val = stats.mannwhitneyu(recent_series, old_series, alternative="two-sided")
    is_significant = bool(p_val < alpha)

    # Deficient years: June-Sept rain <= 80% of the 1981-2010 June-Sept mean (whatever metric is tested)
    jjas_old = d_rain[(d_rain["year"] >= 1981) & (d_rain["year"] <= 2010)]["jjas_rainfall_mm"].dropna()
    deficient_threshold = 0.80 * float(jjas_old.mean()) if len(jjas_old) else float("nan")
    deficient_years = d_rain[d_rain["jjas_rainfall_mm"] <= deficient_threshold]["year"].tolist()

    # Rule evaluation (p is raw here; apply_correction() re-labels with p corrected across districts)
    change = _period_label(change_pct, 10.0, float(p_val), alpha, "Rainfall change", "%")
    plan_label, plan_rationale = plan_rain_check(plan_value, old_mean, metric)
    label, rationale = combine((plan_label, plan_rationale), change)

    return {
        "claim_type": "rainfall_normal",
        "census_code": census_code,
        "metric": col,
        "plan_value": plan_value,
        "plan_check": plan_label,
        "plan_rationale": plan_rationale,
        "old_mean_mm": round(old_mean, 1),
        "recent_mean_mm": round(recent_mean, 1),
        "change_pct": round(change_pct, 2),
        "p_value": round(float(p_val), 4),
        "is_significant": is_significant,
        "deficient_threshold_mm": round(deficient_threshold, 1) if deficient_threshold == deficient_threshold else None,
        "deficient_years": deficient_years,
        "label": label,
        "rationale": rationale
    }


# ---------------------------------------------------------
# 2. ONSET NORMAL TOOL
# ---------------------------------------------------------

def check_onset_normal(census_code: int,
                       rain_df: Optional[pd.DataFrame] = None,
                       alpha: float = 0.05,
                       plan_week: Optional[Tuple[int, int]] = None) -> Dict[str, any]:
    """Check onset_normal claim rule:
    - supported: Median onset shift under 7 days, or not significant
    - contradicted: Shift of 7+ days AND significant (p < 0.05)
    - otherwise: not_enough_evidence
    
    Periods: old 1981-2010, recent 2011-2025.
    """
    _, rain_df = _load_data_if_needed(rain_df=rain_df)

    d_rain = rain_df[rain_df["census_code_2011"] == census_code]
    if d_rain.empty:
        return {
            "claim_type": "onset_normal",
            "census_code": census_code,
            "label": "not_enough_evidence",
            "rationale": "No rainfall records available for this district code."
        }

    old_onsets = d_rain[(d_rain["year"] >= 1981) & (d_rain["year"] <= 2010)]["onset_doy"].dropna()
    recent_onsets = d_rain[(d_rain["year"] >= 2011) & (d_rain["year"] <= 2025)]["onset_doy"].dropna()

    if len(old_onsets) < MIN_OLD_YEARS or len(recent_onsets) < MIN_RECENT_YEARS:
        return {
            "claim_type": "onset_normal",
            "census_code": census_code,
            "old_sample_size": len(old_onsets),
            "recent_sample_size": len(recent_onsets),
            "label": "not_enough_evidence",
            "rationale": "Insufficient onset records across old/recent periods."
        }

    old_median = float(old_onsets.median())
    recent_median = float(recent_onsets.median())
    shift_days = abs(recent_median - old_median)

    u_stat, p_val = stats.mannwhitneyu(recent_onsets, old_onsets, alternative="two-sided")
    is_significant = bool(p_val < alpha)

    change = _period_label(shift_days, 7.0, float(p_val), alpha, "Median onset shift", " days")
    plan_label, plan_rationale = plan_onset_check(plan_week, old_median)
    label, rationale = combine((plan_label, plan_rationale), change)

    return {
        "claim_type": "onset_normal",
        "census_code": census_code,
        "old_median_doy": round(old_median, 1),
        "recent_median_doy": round(recent_median, 1),
        "shift_days": round(shift_days, 1),
        "signed_shift_days": round(recent_median - old_median, 1),  # negative = earlier onset
        "plan_week_doy": list(plan_week) if plan_week else None,
        "plan_check": plan_label,
        "plan_rationale": plan_rationale,
        "p_value": round(float(p_val), 4),
        "is_significant": is_significant,
        "label": label,
        "rationale": rationale
    }


# ---------------------------------------------------------
# 3. NORMAL CROP TOOL
# ---------------------------------------------------------

def check_normal_crop(census_code: int,
                      crop_name: str,
                      crop_df: Optional[pd.DataFrame] = None,
                      season: Optional[str] = None) -> Dict[str, any]:
    """Check normal_crop claim rule:
    - supported: Ranked in top 5 in recent window AND area fell by less than 50%
    - contradicted: Ranked below 10th, OR area fell by 50% or more
    - otherwise: not_enough_evidence

    Windows: old 2010-11 to 2012-13, recent 2020-21 to 2022-23 (start years 2010..2012, 2020..2022).
    season: rank within that season (e.g. "Kharif"); None = whole-year totals.
    """
    crop_df, _ = _load_data_if_needed(crop_df=crop_df)
    base = {"claim_type": "normal_crop", "census_code": census_code, "query_crop": crop_name,
            "season": season or "Total"}

    std_crop, mtype, _ = map_crop_name(crop_name)
    if not std_crop:
        return {**base, "label": "not_enough_evidence",
                "rationale": f"Crop name '{crop_name}' could not be matched to crop database."}

    d_crops = crop_df[crop_df["census_code_2011"] == census_code] if not crop_df.empty else crop_df
    if d_crops.empty:
        return {**base, "standard_crop": std_crop, "label": "not_enough_evidence",
                "rationale": "No crop statistics available for this district."}

    table = crop_area_table(d_crops, season)
    std_crop = resolve_crop(std_crop, set(table["standard_crop_name"]))
    base["standard_crop"] = std_crop

    state_crops = state_recent_crops(crop_df, census_code)
    in_state = state_crops is not None and resolve_crop(std_crop, state_crops) in state_crops

    # 1. Crop completely absent from district dataset (for this season)
    if std_crop not in set(table["standard_crop_name"]):
        if in_state:  # rules v2: the state grows it after 2010, this district never does -> below 10th
            return {**base, "label": "contradicted", "contradiction_reason": "recent_data",
                    "rationale": f"Crop '{std_crop}' is never recorded in the district though the state grows it (2011-2022)."}
        return {**base, "label": "not_enough_evidence",
                "rationale": f"Crop '{std_crop}' is completely absent from the district crop dataset."}

    old_t = table[table["start_year"].isin([2010, 2011, 2012])]
    recent_t = table[table["start_year"].isin([2020, 2021, 2022])]
    if recent_t.empty or recent_t["area"].dropna().empty:
        return {**base, "label": "not_enough_evidence",
                "rationale": "No valid crop area statistics in recent window (2020-21 to 2022-23)."}

    recent_crop_areas = (recent_t[recent_t["area"] > 0].groupby("standard_crop_name")["area"].mean()
                         .sort_values(ascending=False))
    old_crop = old_t[old_t["standard_crop_name"] == std_crop]["area"].dropna()
    old_mean_area = float(old_crop.mean()) if not old_crop.empty else 0.0

    # 2. Crop present in dataset but absent/unranked in recent period
    if std_crop not in recent_crop_areas.index:
        rec = recent_t[recent_t["standard_crop_name"] == std_crop]
        # rules v2: no rows after 2010 is missing data unless the state still grows the crop
        has_incomplete_recent = (rec.empty and not in_state) or (not rec.empty and rec["area"].isna().all())
        if has_incomplete_recent or old_t.empty or recent_t.empty:
            return {**base, "label": "not_enough_evidence",
                    "rationale": f"Crop '{std_crop}' data coverage is incomplete in the historical or recent window."}
        if old_mean_area > 0:
            return {**base, "old_window_mean_area_ha": round(old_mean_area, 1),
                    "recent_window_mean_area_ha": 0.0, "recent_rank": len(recent_crop_areas) + 1,
                    "total_crops_ranked": len(recent_crop_areas), "area_fall_pct": 100.0,
                    "label": "contradicted", "contradiction_reason": "recent_data",
                    "rationale": f"Crop '{std_crop}' was grown historically ({old_mean_area:.1f} ha) but declined to zero in the fully observed recent window."}
        return {**base, "label": "not_enough_evidence",
                "rationale": f"Crop '{std_crop}' was unrecorded or zero in both historical and recent windows."}

    # 3. Crop present and ranked in recent period
    recent_rank = int(recent_crop_areas.index.get_loc(std_crop)) + 1
    recent_mean_area = float(recent_crop_areas[std_crop])
    area_fall_pct = ((old_mean_area - recent_mean_area) / old_mean_area) * 100.0 if old_mean_area > 0 else -100.0

    if recent_rank <= 5 and area_fall_pct < 50.0:
        label = "supported"
        rationale = f"Crop '{std_crop}' ranked #{recent_rank} in recent window and area fell by {area_fall_pct:.1f}% (< 50%)."
    elif recent_rank > 10 or area_fall_pct >= 50.0:
        label = "contradicted"
        reasons = []
        if recent_rank > 10:
            reasons.append(f"ranked #{recent_rank} (below 10th)")
        if area_fall_pct >= 50.0:
            reasons.append(f"area fell by {area_fall_pct:.1f}% (>= 50%)")
        rationale = f"Contradicted: {' and '.join(reasons)}."
    else:
        label = "not_enough_evidence"
        rationale = f"Crop '{std_crop}' ranked #{recent_rank} (between 6 and 10) with area fall {area_fall_pct:.1f}%."

    return {**base, "old_window_mean_area_ha": round(old_mean_area, 1),
            "recent_window_mean_area_ha": round(recent_mean_area, 1),
            "area_fall_pct": round(area_fall_pct, 1), "recent_rank": recent_rank,
            "total_crops_ranked": len(recent_crop_areas), "label": label, "rationale": rationale}


# ---------------------------------------------------------
# 4. SOWING WINDOW TOOL
# ---------------------------------------------------------

def check_sowing_window(census_code: int,
                        start_month: int,
                        start_week: int,
                        end_month: int,
                        end_week: int,
                        rain_df: Optional[pd.DataFrame] = None,
                        season: Optional[str] = None) -> Dict[str, any]:
    """Check sowing_window claim rule:
    - supported: Recent median onset falls inside the window
    - contradicted: Recent median onset more than 7 days outside the window
    - otherwise: not_enough_evidence
    
    For Rabi windows (or season='rabi'): returns not_enough_evidence with reason 'rabi_window_not_checked'.
    """
    w_start_doy = month_week_to_doy(start_month, start_week, is_end=False)
    w_end_doy = month_week_to_doy(end_month, end_week, is_end=True)

    # 1. Explicit Rabi window check
    if season and str(season).strip().lower() in ("rabi", "summer"):
        return {
            "claim_type": "sowing_window",
            "census_code": census_code,
            "season": str(season).strip().lower(),
            "window_start_doy": w_start_doy,
            "window_end_doy": w_end_doy,
            "label": "not_enough_evidence",
            "reason": "rabi_window_not_checked",
            "rationale": "Rabi sowing window is not evaluated against June SW monsoon onset (rabi_window_not_checked)."
        }

    onset_res = check_onset_normal(census_code, rain_df=rain_df)
    if onset_res["label"] == "not_enough_evidence" or "recent_median_doy" not in onset_res:
        return {
            "claim_type": "sowing_window",
            "census_code": census_code,
            "season": season or "kharif",
            "window_start_doy": w_start_doy,
            "window_end_doy": w_end_doy,
            "label": "not_enough_evidence",
            "rationale": "Could not determine recent median onset for this district."
        }

    recent_onset_doy = onset_res["recent_median_doy"]

    # Days outside window
    if w_start_doy <= recent_onset_doy <= w_end_doy:
        days_diff = 0
        label = "supported"
        rationale = f"Recent median onset (Day {recent_onset_doy:.1f}) falls within window [Day {w_start_doy}, Day {w_end_doy}]."
    elif recent_onset_doy < w_start_doy:
        days_diff = w_start_doy - recent_onset_doy
        if days_diff > 7:
            label = "contradicted"
            rationale = f"Onset occurs {days_diff:.1f} days before window start (> 7 days outside)."
        else:
            label = "not_enough_evidence"
            rationale = f"Onset is slightly early ({days_diff:.1f} days before window, <= 7 days threshold)."
    else:
        days_diff = recent_onset_doy - w_end_doy
        if days_diff > 7:
            label = "contradicted"
            rationale = f"Onset occurs {days_diff:.1f} days after window end (> 7 days outside)."
        else:
            label = "not_enough_evidence"
            rationale = f"Onset is slightly late ({days_diff:.1f} days after window, <= 7 days threshold)."

    return {
        "claim_type": "sowing_window",
        "census_code": census_code,
        "season": season or "kharif",
        "window_start_doy": w_start_doy,
        "window_end_doy": w_end_doy,
        "recent_median_onset_doy": recent_onset_doy,
        "days_diff": round(days_diff, 1),
        "label": label,
        "rationale": rationale
    }


# ---------------------------------------------------------
# 5. RECOMMENDED ACTION TOOL
# ---------------------------------------------------------

def check_recommended_action(census_code: int,
                             crop_name: str,
                             crop_df: Optional[pd.DataFrame] = None,
                             rain_df: Optional[pd.DataFrame] = None,
                             season: Optional[str] = None) -> Dict[str, any]:
    """Check recommended_action claim rule:
    - supported: Crop grown in recent window AND its area share rises in deficient years
    - contradicted: Crop never recorded in the district from 2011-12 to 2022-23
    - otherwise: not_enough_evidence

    Deficient year: June-September rain <= 80% of 1981-2010 mean.
    season: area shares within that season (e.g. "Kharif"); None = whole-year totals.
    """
    crop_df, rain_df = _load_data_if_needed(crop_df=crop_df, rain_df=rain_df)
    base = {"claim_type": "recommended_action", "census_code": census_code, "query_crop": crop_name,
            "season": season or "Total"}

    std_crop, _, _ = map_crop_name(crop_name)
    if not std_crop:
        return {**base, "label": "not_enough_evidence", "rationale": f"Crop '{crop_name}' could not be matched."}

    d_crops = crop_df[crop_df["census_code_2011"] == census_code] if not crop_df.empty else crop_df
    if d_crops.empty:
        return {**base, "standard_crop": std_crop, "label": "not_enough_evidence",
                "rationale": "No crop records for district."}

    table = crop_area_table(d_crops, season)
    std_crop = resolve_crop(std_crop, set(table["standard_crop_name"]))
    base["standard_crop"] = std_crop

    # Was the crop EVER recorded in the district from 2011-12 to 2022-23 (start years 2011..2022)?
    period = table[(table["start_year"] >= 2011) & (table["start_year"] <= 2022)]
    recorded = set(period[period["area"] > 0]["standard_crop_name"])
    if std_crop not in recorded:
        state_crops = state_recent_crops(crop_df, census_code)
        if state_crops is not None and resolve_crop(std_crop, state_crops) not in state_crops:
            return {**base, "ever_recorded_2011_2022": False, "label": "not_enough_evidence",
                    "rationale": f"Crop '{std_crop}' has no data after 2010 in the state (missing data)."}
        return {**base, "ever_recorded_2011_2022": False, "label": "contradicted", "contradiction_reason": "recent_data",
                "rationale": f"Crop '{std_crop}' was NEVER recorded in the district from 2011-12 to 2022-23."}

    recent = table[table["start_year"].isin([2020, 2021, 2022]) & (table["standard_crop_name"] == std_crop)]
    grown_in_recent = bool((recent["area"] > 0).any())

    rf_info = check_rainfall_normal(census_code, rain_df=rain_df)
    deficient_years = set(rf_info.get("deficient_years", []))

    total_area_by_year = table.groupby("start_year")["area"].sum()
    crop_area_by_year = table[table["standard_crop_name"] == std_crop].groupby("start_year")["area"].sum()
    shares_df = pd.DataFrame({"total": total_area_by_year, "crop": crop_area_by_year}).fillna(0.0)
    shares_df["share"] = np.where(shares_df["total"] > 0, shares_df["crop"] / shares_df["total"] * 100.0, 0.0)

    def_shares = shares_df[shares_df.index.isin(deficient_years)]["share"]
    norm_shares = shares_df[~shares_df.index.isin(deficient_years) & (shares_df.index >= 1997)]["share"]
    def_share_mean = float(def_shares.mean()) if not def_shares.empty else 0.0
    norm_share_mean = float(norm_shares.mean()) if not norm_shares.empty else 0.0
    share_rises = bool(def_share_mean > norm_share_mean)

    if grown_in_recent and share_rises and def_share_mean > 0:
        label = "supported"
        rationale = (f"Crop '{std_crop}' is grown in recent window and its area share rises in deficient years "
                     f"({def_share_mean:.2f}% vs {norm_share_mean:.2f}% in normal years).")
    else:
        label = "not_enough_evidence"
        rationale = (f"Crop '{std_crop}' recorded, but did not show area share rise in deficient years "
                     f"({def_share_mean:.2f}% vs {norm_share_mean:.2f}% normal, recent={grown_in_recent}).")

    return {**base, "ever_recorded_2011_2022": True, "grown_in_recent_window": grown_in_recent,
            "deficient_years_used": sorted(int(y) for y in def_shares.index),
            "deficient_years_area_share_pct": round(def_share_mean, 2),
            "normal_years_area_share_pct": round(norm_share_mean, 2),
            "share_rises_in_deficient": share_rises, "label": label, "rationale": rationale}


# Every check returns "contradiction_reason" (None unless contradicted): plan_figure or recent_data.
# (Separate from the existing "reason" note, e.g. "rabi_window_not_checked".)
def _with_reason(fn):
    import functools

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        out = fn(*args, **kwargs)
        if out.get("label") != "contradicted" or not out.get("contradiction_reason"):
            _reason(out)
        return out
    return wrapped


check_rainfall_normal = _with_reason(check_rainfall_normal)
check_onset_normal = _with_reason(check_onset_normal)
check_normal_crop = _with_reason(check_normal_crop)
check_sowing_window = _with_reason(check_sowing_window)
check_recommended_action = _with_reason(check_recommended_action)
