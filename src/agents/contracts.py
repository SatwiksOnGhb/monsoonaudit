"""Shared contract pieces used by all agents (labels, tool specs, rules, schemas).

If the team's contracts/ folder uses different label strings, change LABELS only here.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
NEE = "not_enough_evidence"
LABELS = (SUPPORTED, CONTRADICTED, NEE)

MAX_TOOL_CALLS = 6
MAX_RETRIES = 2  # times the Verifier may send a claim back

# Rule constants the Judge may mention without a citation (thresholds, ranks).
RULE_NUMBERS = {0.05, 5.0, 7.0, 10.0, 50.0, 20.0, 3.0, 2.5, 64.5, 80.0, 14.0, 2.0}

# Fallback copy of the decision rules. contracts/decision_rules.md wins if it exists.
DEFAULT_RULES = """\
Missing data always gives "not_enough_evidence".
| Claim type | supported | contradicted | otherwise |
| rainfall_normal | Plan figure within 20% of 1981-2010 mean AND (change under 10% or not significant) | Plan figure 20%+ away from 1981-2010 mean (and 10+ mm / 2+ days away), OR change 10%+ AND significant (corrected p < 0.05) | not_enough_evidence |
| onset_normal | Plan onset week within 14 days of 1981-2010 median onset AND (shift under 7 days or not significant) | Plan onset week 14+ days from 1981-2010 median, OR shift of 7+ days AND significant | not_enough_evidence |
| normal_crop | Ranked in top 5 in recent window AND area fell by less than 50% | In the crop data but ranked below 10th, OR area fell by 50% or more | not_enough_evidence (also crop missing from crop data) |
| sowing_window | Kharif only: recent median onset falls inside the window | Kharif only: onset more than 7 days outside the window | not_enough_evidence (also all Rabi/Summer windows) |
| recommended_action | Crop grown in recent window AND its area share rises in deficient years | Crop never recorded in the district 2011-12 to 2022-23 | not_enough_evidence |
Periods: rainfall old 1981-2010, recent 2011-2025. Crop windows old 2010-2012, recent 2020-2022 (start year).
"""


def load_rules(root: Path | None = None) -> str:
    p = (root or Path.cwd()) / "contracts" / "decision_rules.md"
    return p.read_text(encoding="utf-8") if p.exists() else DEFAULT_RULES


# ---------- Tool specs given to the Investigator (names/inputs fixed on day 1) ----------
def _spec(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}

_Y = {"type": "integer"}
_SEASON = {"type": "string", "description": "Kharif, Rabi, Summer, Whole Year or Total"}
_PERIOD = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
           "description": "[first_year, last_year]"}

TOOL_SPECS = [
    _spec("seasonal_rainfall", "Mean June-September rain (mm) and value per year.",
          {"first_year": _Y, "last_year": _Y}, ["first_year", "last_year"]),
    _spec("annual_rainfall", "Mean yearly rain (mm) and value per year.",
          {"first_year": _Y, "last_year": _Y}, ["first_year", "last_year"]),
    _spec("monsoon_onset", "Monsoon onset date per year and the median.",
          {"first_year": _Y, "last_year": _Y}, ["first_year", "last_year"]),
    _spec("dry_spells", "Dry spells after onset per year and the mean.",
          {"first_year": _Y, "last_year": _Y, "min_days": _Y}, ["first_year", "last_year", "min_days"]),
    _spec("heavy_rain_days", "Heavy-rain days (>=64.5 mm) per year and the mean.",
          {"first_year": _Y, "last_year": _Y}, ["first_year", "last_year"]),
    _spec("deficient_years", "Deficient monsoon years in 1981-2025.", {}, []),
    _spec("top_crops", "Crops ranked by mean area (ha) over the years and season.",
          {"first_year": _Y, "last_year": _Y, "season": _SEASON}, ["first_year", "last_year", "season"]),
    _spec("crop_area_change", "Area change (%) from old (2010-2012) to recent (2020-2022) window.",
          {"crop": {"type": "string"}, "season": _SEASON}, ["crop", "season"]),
    _spec("crop_trend", "Sen's slope (ha/year) and Mann-Kendall p-value of crop area 1997-2022.",
          {"crop": {"type": "string"}, "season": _SEASON}, ["crop", "season"]),
    _spec("drought_shift", "Crop area share in deficient years minus normal years (percentage points).",
          {"crop": {"type": "string"}, "season": _SEASON}, ["crop", "season"]),
    _spec("compare_periods",
          "Old mean, recent mean, change (%; onset: days), Mann-Whitney p (raw and corrected), Mann-Kendall trend.",
          {"measure": {"type": "string", "enum": ["seasonal_rainfall", "annual_rainfall", "onset_day",
                                                  "dry_spells", "heavy_rain_days",
                                                  "ne_monsoon_rainfall", "winter_rainfall", "summer_rainfall",
                                                  "sw_monsoon_rainy_days", "ne_monsoon_rainy_days",
                                                  "winter_rainy_days", "summer_rainy_days", "annual_rainy_days"]},
           "old": _PERIOD, "recent": _PERIOD}, ["measure", "old", "recent"]),
]
TOOL_NAMES = {t["function"]["name"] for t in TOOL_SPECS}

INVESTIGATOR_GUIDE = """\
- rainfall_normal: compare_periods(measure=<the claim view's "measure">, old=[1981, 2010], recent=[2011, 2025]).
- onset_normal: compare_periods(measure="onset_day", old=[1981, 2010], recent=[2011, 2025]).
- normal_crop: top_crops(first_year=2020, last_year=2022, season=<claim season>) and crop_area_change(crop=<claim crop>, season=<claim season>).
- sowing_window: monsoon_onset(first_year=2011, last_year=2025).
- recommended_action: top_crops(first_year=2020, last_year=2022, season="Kharif"), crop_area_change(crop=<recommended_crop>, season="Kharif") and drought_shift(crop=<recommended_crop>, season="Kharif").
"""

# Tools offered to the Investigator per claim type (fewer tools = fewer tokens and fewer wrong calls).
TOOLS_FOR_TYPE = {
    "rainfall_normal": {"compare_periods", "seasonal_rainfall", "annual_rainfall"},
    "onset_normal": {"compare_periods", "monsoon_onset"},
    "normal_crop": {"top_crops", "crop_area_change", "crop_trend"},
    "sowing_window": {"monsoon_onset"},
    "recommended_action": {"top_crops", "drought_shift", "crop_area_change"},
}


def tools_for(claim_type: str) -> list[dict]:
    names = TOOLS_FOR_TYPE.get(claim_type, TOOL_NAMES)
    return [t for t in TOOL_SPECS if t["function"]["name"] in names]


def _ddmm_doy(s: str) -> int | None:
    import datetime as dt
    try:
        d, m = (int(x) for x in str(s).split("-")[:2])
        return dt.date(2001, m, d).timetuple().tm_yday
    except (ValueError, TypeError):
        return None


_SEASON = {"monsoon": "sw_monsoon", "sw_monsoon": "sw_monsoon", "annual": "annual",
           "ne_monsoon": "ne_monsoon", "winter": "winter", "summer": "summer"}


def rain_measure(params: dict) -> str | None:
    """compare_periods measure for a rainfall claim (season x rainfall/rainy days)."""
    season = _SEASON.get(str(params.get("period") or "").lower())
    metric = params.get("metric") or "rainfall_mm"
    if season is None:
        return None
    if metric == "rainfall_mm":
        return {"sw_monsoon": "seasonal_rainfall", "annual": "annual_rainfall"}.get(season, f"{season}_rainfall")
    if metric == "rainy_days":
        return f"{season}_rainy_days"
    return None


def plan_value(params: dict):
    v = params.get("value", params.get("value_mm"))
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def plan_onset_doy(params: dict) -> tuple[int, int] | None:
    """The plan's onset week as (first, last) day of year: week of a month (week 4 = to month end),
    or a standard meteorological week number."""
    import calendar
    m, w = params.get("onset_month"), params.get("onset_week_of_month")
    try:
        if m and w:
            m, w = int(m), int(w)
            first = _ddmm_doy(f"{7 * (w - 1) + 1:02d}-{m:02d}")
            last_day = calendar.monthrange(2001, m)[1] if w >= 4 else 7 * w
            return first, _ddmm_doy(f"{last_day:02d}-{m:02d}")
        if params.get("onset_week"):
            n = int(params["onset_week"])
            return 7 * (n - 1) + 1, 7 * n
    except (TypeError, ValueError):
        return None
    return None


def claim_view(claim: dict) -> dict:
    """What the agents see of a claim. Code adds plain unit conversions (day of year, which measure)
    so the LLM compares numbers instead of decoding dates or season names (not a judgement)."""
    v = {k: claim.get(k) for k in ("claim_id", "claim_type", "text", "params")}
    p = claim.get("params") or {}
    t = claim.get("claim_type")
    if t == "sowing_window":
        s, e = _ddmm_doy(p.get("start_date")), _ddmm_doy(p.get("end_date"))
        if s and e:
            v["window_start_doy"], v["window_end_doy"] = s, e
    elif t == "rainfall_normal":
        v["measure"], v["plan_value"] = rain_measure(p), plan_value(p)
    elif t == "onset_normal":
        w = plan_onset_doy(p)
        if w:
            v["plan_onset_start_doy"], v["plan_onset_end_doy"] = w
    return v


# ---------- Schemas ----------
REASONS = ("plan_figure", "recent_data")  # why a claim is contradicted (Person 3's expected_reason)


class JudgeOutput(BaseModel):
    label: Literal["supported", "contradicted", "not_enough_evidence"]
    reason: Optional[Literal["plan_figure", "recent_data"]] = None
    explanation: str = Field(min_length=1)
    cited_call_ids: list[str] = []

    @field_validator("reason", mode="before")
    @classmethod
    def tidy_reason(cls, v):
        v = (str(v).strip().lower() if v is not None else None)
        return v if v in REASONS else None  # "null", "", "n/a" -> None; the code check catches a missing reason
    # Why earlier attempts in this judge() call were invalid. Set by code, never by the LLM.
    errors: list[dict] = Field(default_factory=list, exclude=True)

    @field_validator("explanation")
    @classmethod
    def max_three_sentences(cls, v: str) -> str:
        n = len([s for s in re.split(r"(?<=[.!?])\s+", v.strip()) if s])
        if n > 3:
            raise ValueError(f"explanation has {n} sentences; max 3")
        return v


class VerifierLLMOutput(BaseModel):
    follows_rule: bool
    reason: str = ""


class Verdict(BaseModel):
    claim_id: str
    census_code_2011: int
    system: str
    label: Literal["supported", "contradicted", "not_enough_evidence"]
    evidence: list[dict]
    explanation: str
    verifier: Literal["passed", "disputed", "skipped", "error"]
    reason: Optional[str] = None     # plan_figure | recent_data when label is contradicted, else None
    check_status: Optional[str] = None  # from Person 3: checkable | nee_by_rule
    eval_id: Optional[str] = None       # set when the claim comes from the shared evaluation set
    rounds: int
    cited_call_ids: list[str] = []
    prompt_versions: dict = {}
    seconds: float = 0.0
    judge_errors: list[dict] = []   # every invalid Judge reply: round, attempt, error, raw reply
    rule_checks: list[dict] = []    # per round: Judge label, code rule label, reason


def check_key(claim: dict) -> tuple:
    """Claims in one district with the same key ask the same evidence question under the same rule,
    so their verdicts are identical; the runner checks one and reuses it for the rest."""
    p, t = claim.get("params") or {}, claim.get("claim_type")
    if t == "recommended_action":
        return (t, str(p.get("recommended_crop")).lower())
    if t == "normal_crop":
        return (t, str(p.get("crop")).lower(), p.get("season"))
    if t == "sowing_window":
        return (t, p.get("start_date"), p.get("end_date"), p.get("season"))
    if t == "rainfall_normal":
        return (t, p.get("period"), p.get("metric") or "rainfall_mm", plan_value(p))
    if t == "onset_normal":
        return (t, p.get("onset_month"), p.get("onset_week_of_month"), p.get("onset_week"))
    return (t, claim.get("claim_id"))  # unknown type: never shared
