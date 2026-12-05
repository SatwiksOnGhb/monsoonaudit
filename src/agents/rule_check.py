"""Rule check in plain code: works out the label the decision rules give for the evidence gathered.

The Verifier compares this with the Judge's label and sends the claim back if they differ.
It mirrors contracts/decision_rules.md; change both together.

rule_label() returns (label, reason). label is None when code cannot decide (unknown claim type,
Rabi/Summer sowing window, non-mm rainfall metric); then the LLM Verifier decides as before.

Score old verdicts against the rules (no LLM):
    python -m src.agents.rule_check outputs_pilot/pilot [--system agents]
"""
from __future__ import annotations

import re

from .contracts import CONTRADICTED, NEE, SUPPORTED, claim_view, plan_onset_doy, plan_value, rain_measure

RULE_CHECK_VERSION = "v3"  # rules v2 + reason field + state-level crops (10 Nov)

# Rules v2: a crop missing from the crop data -> not_enough_evidence (missing data != not grown);
# a crop in the data but outside the top-10 -> contradicted.
ABSENT_CROP_LABEL = NEE
# Rules v2: sowing windows are checked for Kharif only; Rabi/Summer windows -> not_enough_evidence.
SOWING_SEASONS_CHECKED = {"Kharif", "Total", "Whole Year", None, ""}
PLAN_PCT, PLAN_MM, PLAN_DAYS, PLAN_ONSET_DAYS = 20.0, 10.0, 2.0, 14.0

RAIN_PCT, ONSET_DAYS, P_SIG = 10.0, 7.0, 0.05
TOP_OK, TOP_BAD, FALL_BAD = 5, 10, -50.0
SOW_SLACK = 7.0
OLD_RAIN, RECENT_RAIN = [1981, 2010], [2011, 2025]
RECENT_CROP = (2020, 2022)

try:  # plan names -> crop data names (pure data; Person 3's crop_names.csv will replace it)
    from .standin_tools import CROP_ALIASES
except Exception:  # pragma: no cover
    CROP_ALIASES = {}


def _key(s) -> str:
    return re.sub(r"[^a-z]", "", str(s or "").lower())


def same_crop(a, b) -> bool:
    ka, kb = _key(a), _key(b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    ca, cb = _key(CROP_ALIASES.get(ka, a)), _key(CROP_ALIASES.get(kb, b))
    return ca == cb


def _season(s) -> str:
    return str(s or "Total").strip().lower()


def _calls(evidence, tool, **want):
    """Evidence items from `tool` whose args match `want` (lists compared as lists)."""
    out = []
    for e in evidence:
        if e.get("tool") != tool:
            continue
        a = e.get("args") or {}
        if all(_eq(a.get(k), v) for k, v in want.items()):
            out.append(e)
    return out


def _eq(x, v):
    if callable(v):
        return v(x)
    if isinstance(v, (list, tuple)):
        return isinstance(x, (list, tuple)) and [int(i) for i in x] == [int(i) for i in v]
    return x == v


def _value(items):
    """First non-empty value among matching calls."""
    for e in items:
        if e.get("value") not in (None, {}, []):
            return e["value"], e.get("call_id")
    return None, None


_NEVER = re.compile(r"\b(never|not) recorded\b", re.I)  # "never recorded" (stand-in), "not recorded" (mock)


def _never_recorded(items) -> bool:
    return any(_NEVER.search(str(e.get("note", ""))) for e in items)


# ---------------- per claim type ----------------
def _change_part(v, cid, threshold, unit):
    change, p = v.get("change"), v.get("p_adj", v.get("p_value"))
    if change is None:
        return NEE, f"compare_periods [{cid}] gives no change"
    if abs(change) < threshold:
        return SUPPORTED, f"change {change} {unit} [{cid}] is under {threshold:g}"
    if p is None:
        return NEE, f"change {change} {unit} [{cid}] but no p_adj"
    if p < P_SIG:
        return CONTRADICTED, f"change {change} {unit} with p_adj {p} [{cid}]: {threshold:g}+ and below {P_SIG}"
    return SUPPORTED, f"change {change} {unit} [{cid}] is not significant (p_adj {p})"


def _combine(plan, change):
    """Rules v2: contradicted if EITHER part contradicts; supported only if every part present supports."""
    (pl, pw), (cl, cw) = plan, change
    if CONTRADICTED in (pl, cl):
        return CONTRADICTED, pw if pl == CONTRADICTED else cw
    if pl in (SUPPORTED, None) and cl == SUPPORTED:
        return SUPPORTED, (pw + "; " if pw else "") + cw
    return NEE, cw if cl != SUPPORTED else pw


def _compare_value(evidence, measure):
    return _value(_calls(evidence, "compare_periods", measure=measure, old=OLD_RAIN, recent=RECENT_RAIN))


def _compare(evidence, measure, threshold, unit):
    v, cid = _compare_value(evidence, measure)
    if v is None:
        return NEE, f"compare_periods({measure}, {OLD_RAIN} vs {RECENT_RAIN}) has no value"
    return _change_part(v, cid, threshold, unit)


PLAN_FIGURE, RECENT_DATA = "plan_figure", "recent_data"  # reason values (Person 3's expected_reason)


def _rain_parts(claim, evidence):
    """(plan_part, change_part) or (None, (label, why)) when the check cannot run."""
    p = claim.get("params") or {}
    measure = rain_measure(p)
    if measure is None:
        return None, (None, f"period {p.get('period')} / metric {p.get('metric')} has no rule tool")
    v, cid = _compare_value(evidence, measure)
    if v is None:
        return None, (NEE, f"compare_periods({measure}, {OLD_RAIN} vs {RECENT_RAIN}) has no value")
    change = _change_part(v, cid, RAIN_PCT, "%")
    plan, old = plan_value(p), v.get("old_mean")
    if plan is None or not old:
        return (None, ""), change
    gap = abs(plan - old)
    pct = 100 * gap / old
    floor = PLAN_DAYS if measure.endswith("_days") else PLAN_MM
    if pct >= PLAN_PCT and gap >= floor:
        pl = (CONTRADICTED, f"plan figure {plan:g} is {pct:.1f}% from the 1981-2010 mean {old} [{cid}]")
    else:
        pl = (SUPPORTED, f"plan figure {plan:g} is within {PLAN_PCT:g}% (or {floor:g}) of the 1981-2010 mean {old} [{cid}]")
    return pl, change


def _rainfall(claim, evidence):
    pl, ch = _rain_parts(claim, evidence)
    return ch if pl is None else _combine(pl, ch)


def _onset_parts(claim, evidence):
    v, cid = _compare_value(evidence, "onset_day")
    if v is None:
        return None, (NEE, f"compare_periods(onset_day, {OLD_RAIN} vs {RECENT_RAIN}) has no value")
    change = _change_part(v, cid, ONSET_DAYS, "days")
    week, old = plan_onset_doy(claim.get("params") or {}), v.get("old_median", v.get("old_mean"))
    if not week or old is None:
        return (None, ""), change
    s, e = week
    gap = 0 if s <= old <= e else (s - old if old < s else old - e)
    if gap > PLAN_ONSET_DAYS:
        pl = (CONTRADICTED, f"plan onset week {s}-{e} is {gap:g} days from the 1981-2010 median {old} [{cid}]")
    else:
        pl = (SUPPORTED, f"plan onset week {s}-{e} is within {PLAN_ONSET_DAYS:g} days of the 1981-2010 median {old} [{cid}]")
    return pl, change


def _onset(claim, evidence):
    pl, ch = _onset_parts(claim, evidence)
    return ch if pl is None else _combine(pl, ch)


def _ranking(evidence, season):
    """Ranking list from top_crops for the recent window and season, or None."""
    items = _calls(evidence, "top_crops", first_year=RECENT_CROP[0], last_year=RECENT_CROP[1],
                   season=lambda s: _season(s) == _season(season))
    v, cid = _value(items)
    if v is None:
        return None, None
    return v.get("ranking") or [], cid


def _rank_of(crop, ranking):
    for r in ranking:
        if isinstance(r, dict) and same_crop(crop, r.get("crop")):  # skip "... N more" from compacting
            return r.get("rank")
    return None


def _area_change(evidence, crop, season):
    items = _calls(evidence, "crop_area_change", crop=lambda c: same_crop(c, crop),
                   season=lambda s: _season(s) == _season(season))
    v, cid = _value(items)
    return v, cid, items


def _normal_crop(claim, evidence):
    p = claim.get("params") or {}
    crop, season = p.get("crop"), p.get("season", "Total")
    ranking, rcid = _ranking(evidence, season)
    ch, ccid, ch_items = _area_change(evidence, crop, season)
    change = ch.get("change_pct") if ch else None

    if ranking is not None:
        rank = _rank_of(crop, ranking)
        if rank is None:  # not in the list shown: in the data but ranked lower, or missing from the data
            if change is not None and change <= FALL_BAD:
                return CONTRADICTED, f"{crop} area change_pct {change} [{ccid}] is a fall of 50% or more"
            if ch and (ch.get("recent_mean_ha") or 0) > 0:
                return CONTRADICTED, (f"{crop} is in the crop data ({ch.get('recent_mean_ha')} ha [{ccid}]) but not in "
                                      f"the top_crops list [{rcid}], so below 10th")
            if _never_recorded(ch_items):  # the state grows it after 2010, this district never does
                return CONTRADICTED, f"{crop} is never recorded in the district though the state grows it, so below 10th"
            return ABSENT_CROP_LABEL, f"{crop} is not in the top_crops ranking [{rcid}] and has no data (missing)"
        if rank > TOP_BAD:
            return CONTRADICTED, f"{crop} is ranked {rank} [{rcid}], below 10th"
    else:
        rank = None
    if change is not None and change <= FALL_BAD:
        return CONTRADICTED, f"{crop} area change_pct {change} [{ccid}] is a fall of 50% or more"
    if rank is not None and rank <= TOP_OK and change is not None:
        return SUPPORTED, f"{crop} ranked {rank} [{rcid}] and change_pct {change} [{ccid}] is above -50"
    if rank is None:
        return NEE, f"no top_crops 2020-2022 {season} ranking in the evidence"
    if change is None:
        return NEE, f"{crop} ranked {rank} [{rcid}] but no crop_area_change value"
    return NEE, f"{crop} ranked {rank} [{rcid}] (6-10) with change_pct {change} [{ccid}]"


def _sowing(claim, evidence):
    p = claim.get("params") or {}
    if p.get("season") not in SOWING_SEASONS_CHECKED:
        return NEE, f"{p.get('season')} sowing window: the rule checks Kharif windows only"
    view = claim_view(claim)
    s, e = view.get("window_start_doy"), view.get("window_end_doy")
    if not s or not e or s > e:
        return None, "window could not be read as day of year"
    items = _calls(evidence, "monsoon_onset", first_year=lambda y: y is not None and 2011 <= int(y) <= 2025,
                   last_year=lambda y: y is not None and 2011 <= int(y) <= 2025)
    exact = [i for i in items if int(i["args"]["first_year"]) == 2011 and int(i["args"]["last_year"]) == 2025]
    v, cid = _value(exact or items)
    if v is None or v.get("median_doy") is None:
        return NEE, "no recent (2011-2025) monsoon_onset median in the evidence"
    d = float(v["median_doy"])
    if s <= d <= e:
        return SUPPORTED, f"median_doy {d:g} [{cid}] is inside {s}-{e}"
    gap = s - d if d < s else d - e
    if gap > SOW_SLACK:
        return CONTRADICTED, f"median_doy {d:g} [{cid}] is {gap:g} days outside {s}-{e} (more than 7)"
    return NEE, f"median_doy {d:g} [{cid}] is {gap:g} days outside {s}-{e} (7 or fewer)"


def _recommended(claim, evidence):
    p = claim.get("params") or {}
    crop = p.get("recommended_crop")
    ranking, rcid = _ranking(evidence, "Kharif")
    in_rank = ranking is not None and _rank_of(crop, ranking) is not None
    ch, _, _ = _area_change(evidence, crop, "Kharif")
    if not ch:  # the Investigator may have used another season
        ch, _, _ = _area_change(evidence, crop, (claim.get("params") or {}).get("season") or "Total")
    grown = in_rank or bool(ch and (ch.get("recent_mean_ha") or 0) > 0)
    crop_items = [e for e in evidence if e.get("tool") in ("crop_area_change", "crop_trend", "drought_shift")
                  and same_crop((e.get("args") or {}).get("crop"), crop)]
    if not grown and _never_recorded(crop_items):
        return CONTRADICTED, f"a crop tool says {crop} was never recorded in the district"
    if not grown and ch and ch.get("recorded_2011_2022") is False:
        return CONTRADICTED, f"{crop} has no area in the district in 2011-2022 though the state grows it"
    ds, dcid = _value([e for e in crop_items if e.get("tool") == "drought_shift"])
    shift = ds.get("shift_pp") if isinstance(ds, dict) else ds if isinstance(ds, (int, float)) else None
    if grown and shift is not None and shift > 0:
        return SUPPORTED, f"{crop} is grown and drought_shift shift_pp {shift} [{dcid}] is above 0"
    if not grown:
        return NEE, f"no evidence that {crop} is grown in 2020-2022"
    if shift is None:
        return NEE, f"{crop} is grown but drought_shift has no value"
    return NEE, f"{crop} is grown but drought_shift shift_pp {shift} [{dcid}] is not above 0"


CHECKS = {"rainfall_normal": _rainfall, "onset_normal": _onset, "normal_crop": _normal_crop,
          "sowing_window": _sowing, "recommended_action": _recommended}


def acceptable_reasons(claim: dict, evidence: list[dict]) -> set[str]:
    """Reasons that fit a 'contradicted' label: plan_figure if the plan's own number is wrong,
    recent_data if what the data shows now contradicts it (both fit when both checks fail)."""
    t = claim.get("claim_type")
    if t in ("rainfall_normal", "onset_normal"):
        pl, ch = (_rain_parts if t == "rainfall_normal" else _onset_parts)(claim, evidence)
        out = set()
        if pl is not None and pl[0] == CONTRADICTED:
            out.add(PLAN_FIGURE)
        if ch[0] == CONTRADICTED:
            out.add(RECENT_DATA)
        return out
    return {RECENT_DATA}


def rule_label(claim: dict, evidence: list[dict]) -> tuple[str | None, str]:
    """(label the rules give, short reason) or (None, why code cannot decide)."""
    f = CHECKS.get(claim.get("claim_type"))
    if f is None:
        return None, f"no code rule for claim type {claim.get('claim_type')}"
    if not any(e.get("value") not in (None, {}, []) for e in evidence):
        return NEE, "no tool returned a value"
    try:
        return f(claim, evidence)
    except Exception as ex:  # odd evidence shape: let the LLM Verifier decide
        return None, f"code rule check could not read the evidence ({type(ex).__name__}: {ex})"


# ---------------- scoring old verdicts ----------------
def score(out_dir: str, system: str = "agents", claims_dir: str | None = None) -> dict:
    """Compare every non-reused verdict in out_dir/<code>/verdicts_<system>.jsonl with rule_label."""
    import collections
    import json
    from pathlib import Path

    from . import adapters
    from .run import read_jsonl

    cdir = Path(claims_dir or adapters.PATHS["claims"])
    per = collections.defaultdict(lambda: [0, 0, 0])  # type -> [agree, checked, undecidable]
    rows = []
    for vfile in sorted(Path(out_dir).glob(f"*/verdicts_{system}.jsonl")):
        code = vfile.parent.name
        claims = {c["claim_id"]: c for c in adapters.convert_claims(read_jsonl(cdir / f"{code}.jsonl"))}
        for v in read_jsonl(vfile):
            if v.get("reused_from") or v["claim_id"] not in claims:
                continue
            c = claims[v["claim_id"]]
            lab, why = rule_label(c, v.get("evidence") or [])
            t = c["claim_type"]
            if lab is None:
                per[t][2] += 1
                continue
            per[t][1] += 1
            agent = adapters.in_label(v["label"])
            per[t][0] += agent == lab
            if agent != lab:
                rows.append({"claim_id": v["claim_id"], "type": t, "agents": agent, "rules": lab,
                             "verifier": v.get("verifier"), "why": why, "explanation": v.get("explanation", "")[:200]})
    total_a = sum(x[0] for x in per.values())
    total_n = sum(x[1] for x in per.values())
    print(f"{'claim type':<20}{'agree':>8}{'checked':>9}{'skipped':>9}")
    for t, (a, n, u) in sorted(per.items()):
        print(f"{t:<20}{a:>8}{n:>9}{u:>9}")
    print(f"{'all':<20}{total_a:>8}{total_n:>9}   ({100 * total_a / max(total_n, 1):.0f}% agree)")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    return {"agree": total_a, "checked": total_n, "by_type": dict(per), "disagreements": rows}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Score verdicts against the decision rules in code")
    ap.add_argument("out_dir", help="e.g. outputs_pilot/pilot")
    ap.add_argument("--system", default="agents")
    ap.add_argument("--claims-dir", default=None)
    a = ap.parse_args()
    score(a.out_dir, a.system, a.claims_dir)
