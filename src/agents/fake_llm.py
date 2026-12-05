"""A scripted stand-in for the LLM, so the whole loop runs with no API key.

Used by tests and by `run.py --fake-llm` (pipeline dry run). It follows the tool guide and applies
the decision rules in code. It is NOT a baseline; Person 5's rule checker is the real one.
"""
from __future__ import annotations

import json

from .contracts import CONTRADICTED, NEE, SUPPORTED
from .llm_client import FakeLLM

RECENT = [2020, 2022]


def _plan_tools(claim: dict) -> list[tuple[str, dict]]:
    t, p = claim["claim_type"], claim.get("params", {})
    season = p.get("season", "Kharif")
    if t == "rainfall_normal":
        from .contracts import rain_measure
        m = rain_measure(p) or "seasonal_rainfall"
        return [("compare_periods", {"measure": m, "old": [1981, 2010], "recent": [2011, 2025]})]
    if t == "onset_normal":
        return [("compare_periods", {"measure": "onset_day", "old": [1981, 2010], "recent": [2011, 2025]})]
    if t == "normal_crop":
        return [("top_crops", {"first_year": RECENT[0], "last_year": RECENT[1], "season": season}),
                ("crop_area_change", {"crop": p.get("crop"), "season": season})]
    if t == "sowing_window":
        return [("monsoon_onset", {"first_year": 2011, "last_year": 2025})]
    if t == "recommended_action":
        return [("top_crops", {"first_year": RECENT[0], "last_year": RECENT[1], "season": season}),
                ("crop_area_change", {"crop": p.get("recommended_crop"), "season": season}),
                ("drought_shift", {"crop": p.get("recommended_crop"), "season": season})]
    return []


def _ddmm_to_doy(s: str) -> int:
    import datetime as dt
    d, m = (int(x) for x in s.split("-"))
    return (dt.date(2001, m, d) - dt.date(2001, 1, 1)).days + 1


def _decide(claim: dict, ev: list[dict]) -> tuple[str, str, list[str]]:
    t, p = claim["claim_type"], claim.get("params", {})
    by = {e["tool"]: e for e in ev if e.get("value") not in (None, {}, [])}
    try:
        if t in ("rainfall_normal", "onset_normal"):
            e = by["compare_periods"]
            v = e["value"]
            lim = 7 if t == "onset_normal" else 10
            sig = v["p_adj"] < 0.05
            lab = CONTRADICTED if abs(v["change"]) >= lim and sig else SUPPORTED
            return lab, f"Recent change is {v['change']} {v['change_units']} with corrected p {v['p_adj']} [{e['call_id']}].", [e["call_id"]]
        if t == "normal_crop":
            tc = by["top_crops"]
            rank = next((r["rank"] for r in tc["value"]["ranking"] if r["crop"] == p["crop"]), None)
            ch = by.get("crop_area_change")
            chg = ch["value"]["change_pct"] if ch else None
            ids = [tc["call_id"]] + ([ch["call_id"]] if ch else [])
            if rank is None or rank > 10 or (chg is not None and chg <= -50):
                return CONTRADICTED, f"{p['crop']} rank is {rank} [{tc['call_id']}] and area change is {chg}%.", ids
            if rank <= 5 and chg is not None and chg > -50:
                return SUPPORTED, f"{p['crop']} ranks {rank} [{tc['call_id']}] and area changed {chg}% [{ch['call_id']}].", ids
            return NEE, "Evidence is between the rule thresholds.", ids
        if t == "sowing_window":
            e = by["monsoon_onset"]
            med = e["value"]["median_doy"]
            s, en = _ddmm_to_doy(p["start_date"]), _ddmm_to_doy(p["end_date"])
            if s <= med <= en:
                return SUPPORTED, f"Recent median onset {e['value']['median']} is inside the window [{e['call_id']}].", [e["call_id"]]
            if med < s - 7 or med > en + 7:
                return CONTRADICTED, f"Recent median onset {e['value']['median']} is outside the window [{e['call_id']}].", [e["call_id"]]
            return NEE, "Onset is just outside the window.", [e["call_id"]]
        if t == "recommended_action":
            tc = by["top_crops"]
            grown = any(r["crop"] == p["recommended_crop"] for r in tc["value"]["ranking"])
            ds = by.get("drought_shift")
            if not grown:
                return CONTRADICTED, f"{p['recommended_crop']} is not in the recent crop list [{tc['call_id']}].", [tc["call_id"]]
            if ds and ds["value"]["shift_pp"] > 0:
                return SUPPORTED, f"Its share rises by {ds['value']['shift_pp']} pp in deficient years [{ds['call_id']}].", [tc["call_id"], ds["call_id"]]
            return NEE, "Crop is grown but does not gain share in deficient years.", [tc["call_id"]]
    except (KeyError, TypeError, ValueError):
        pass
    return NEE, "Needed evidence is missing.", []


def scripted_responder(overrides: dict | None = None):
    """overrides: {"judge": fn(claim, evidence, default_json) -> json_str} to inject faults in tests."""
    overrides = overrides or {}
    state = {"done": set()}

    def respond(agent, messages, tools):
        user = messages[1]["content"]
        if agent == "investigator":
            claim = json.loads(user.split("\n", 1)[1].split("\n\n")[0])
            key = (claim["claim_id"], len(messages))
            if any(m["role"] == "tool" for m in messages):
                return {"content": "done"}
            calls = [{"id": f"t{i}", "name": n, "arguments": a} for i, (n, a) in enumerate(_plan_tools(claim))]
            state["done"].add(key)
            return {"tool_calls": calls}
        payload = json.loads(user)
        if agent == "judge":
            lab, exp, ids = _decide(payload["claim"], payload["tool_outputs"])
            from .rule_check import acceptable_reasons, rule_label
            code_lab, _ = rule_label(payload["claim"], payload["tool_outputs"])
            if code_lab and code_lab != lab:  # decision rules v2 live in rule_check; follow them
                lab = code_lab
                ids = [e["call_id"] for e in payload["tool_outputs"] if e.get("value") not in (None, {}, [])][:3]
                exp = "The label follows the decision rules for these tool outputs " + " ".join(f"[{i}]" for i in ids) + "."
            reasons = acceptable_reasons(payload["claim"], payload["tool_outputs"]) if lab == CONTRADICTED else set()
            reason = "plan_figure" if "plan_figure" in reasons else ("recent_data" if lab == CONTRADICTED else None)
            out = json.dumps({"label": lab, "reason": reason, "explanation": exp, "cited_call_ids": ids})
            if "judge" in overrides:
                out = overrides["judge"](payload["claim"], payload["tool_outputs"], out)
            return {"content": out}
        if agent == "verifier":
            from .rule_check import rule_label
            lab = rule_label(payload["claim"], payload["tool_outputs"])[0] or _decide(payload["claim"], payload["tool_outputs"])[0]
            ok = lab == payload["judge"]["label"]
            return {"content": json.dumps({"follows_rule": ok, "reason": "" if ok else f"rule gives {lab}"})}
        if agent == "synthesizer":
            return {"content": "The plan says {PLAN}. Data for {YEARS} shows {F1}. "
                               "Suggested update: revise this item to match recent conditions."}
        return {"content": ""}

    return respond


def make_fake_llm(overrides: dict | None = None) -> FakeLLM:
    return FakeLLM(scripted_responder(overrides))
