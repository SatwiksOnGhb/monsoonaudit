"""Synthesizer: code computes counts, freshness and confidence; the LLM only writes words around
placeholders in draft updates, and code fills in every number."""
from __future__ import annotations

import numbers as _numbers
import re

from . import adapters, prompts
from .contracts import CONTRADICTED, NEE, SUPPORTED
from .numbers import flatten_numbers, to_json

_PH = re.compile(r"\{(PLAN|YEARS|F\d+)\}")


def score(verdicts: list[dict]) -> dict:
    """Run errors (verifier == "error") are not claim results, so they are left out of the score."""
    ok = [v for v in verdicts if v.get("verifier") != "error"]
    labels = [adapters.in_label(v["label"]) for v in ok]
    s, c, n = labels.count(SUPPORTED), labels.count(CONTRADICTED), labels.count(NEE)
    total = len(labels)
    decided = s + c
    nee_share = n / total if total else 1.0
    conf = "high" if nee_share < 0.20 else "medium" if nee_share <= 0.40 else "low"
    return {"n_claims": total, "supported": s, "contradicted": c, "not_enough_evidence": n,
            "freshness_score": round(100 * s / decided, 1) if decided >= 5 else None,
            "confidence": conf if decided >= 5 else None}


def _fmt(x) -> str:
    """1 decimal for normal values; keep small values like p = 0.004 readable."""
    if isinstance(x, _numbers.Integral):
        return f"{int(x):,}"
    if isinstance(x, _numbers.Number):
        x = float(x)
        if x != 0 and abs(x) < 0.1:
            return f"{x:.2g}"
        s = f"{x:,.1f}"
        return s[:-2] if s.endswith(".0") else s
    return str(x)


def _unit(key: str, value: dict, e: dict) -> str:
    """Unit for one field of a tool output (the tool's 'units' is only right for means)."""
    k = key.lower()
    if k.startswith("p_") or k.startswith("n_") or k in ("p", "rank", "count", "trend") or k.endswith("_doy"):
        return ""
    if k == "change":
        u = value.get("change_units", "")
        return "%" if u == "%" else f" {u}" if u else ""
    if k.endswith("_pct"):
        return "%"
    if k.endswith("_pp"):
        return " percentage points"
    if k.endswith("_ha"):
        return " ha"
    if "per_year" in k:
        return " ha/year" if "ha" in k else ""
    u = e.get("units", "")
    return "" if not u or u == "%" else f" {u}"


FACT_NAMES = {
    "change_pct": "area change", "old_mean_ha": "area in 2010-12", "recent_mean_ha": "area in 2020-22",
    "change": "change", "old_mean": "old-period mean", "recent_mean": "recent mean",
    "median": "median monsoon onset (day-month)", "shift_pp": "area-share shift in deficient years",
    "sen_slope_ha_per_year": "area trend per year", "mean": "mean",
}


def _label(e: dict, key: str) -> str:
    """Readable fact name, e.g. 'Ragi area change' or 'seasonal rainfall change'."""
    a = e.get("args", {})
    subject = a.get("crop") or (a.get("measure") or "").replace("_", " ")
    name = FACT_NAMES.get(key, key.replace("_", " "))
    return f"{subject} {name}".strip()


FACT_ORDER = ["change_pct", "old_mean_ha", "recent_mean_ha", "change", "old_mean", "recent_mean",
              "median", "shift_pp", "sen_slope_ha_per_year", "mean"]
SKIP_FACTS = {"change_units", "crop", "n_crops", "median_doy", "p_value", "p_adj", "p_adj_note", "trend", "count"}


def facts_for(verdict: dict) -> tuple[dict, dict]:
    """Headline facts (scalars) from the cited tool outputs, most useful first. Returns (values, descriptions)."""
    cited = [e for e in verdict["evidence"] if e["call_id"] in verdict.get("cited_call_ids", [])] or verdict["evidence"]
    items, years = [], []
    for e in cited:
        v = e.get("value")
        if isinstance(v, dict):
            for k, x in v.items():
                if k in SKIP_FACTS or isinstance(x, bool):
                    continue
                if isinstance(x, (_numbers.Number, str)):
                    rank = FACT_ORDER.index(k) if k in FACT_ORDER else len(FACT_ORDER)
                    items.append((rank, _fmt(x) + ("" if isinstance(x, str) else _unit(k, v, e)), _label(e, k)))
                elif k == "ranking" and isinstance(x, list):
                    items.append((len(FACT_ORDER) - 1, ", ".join(r.get("crop", "?") for r in x[:5]),
                                  f"top 5 crops from {e['tool']}"))
        elif isinstance(v, _numbers.Number) and not isinstance(v, bool):
            items.append((len(FACT_ORDER), _fmt(v) + f" {e.get('units', '')}".rstrip(), f"{e['tool']} value"))
        years += [int(y) for y in flatten_numbers(e.get("years")) if 1900 <= abs(y) <= 2100]
    items.sort(key=lambda t: t[0])  # stable: keeps tool order within a priority
    vals = {f"F{i}": val for i, (_, val, _) in enumerate(items, 1)}
    desc = {f"F{i}": d for i, (_, _, d) in enumerate(items, 1)}
    years = [abs(y) for y in years]  # "2011-2025" parses as 2011 and -2025
    vals["YEARS"] = f"{min(years)}-{max(years)}" if years else "recent years"
    return vals, desc


def check_draft(text: str, vals: dict) -> str | None:
    """None if the LLM's draft is usable, else the reason it is rejected."""
    if not text:
        return "empty reply"
    if "{PLAN}" not in text:
        return "missing {PLAN}"
    if re.search(r"\d", _PH.sub("", text)):
        return "typed its own digits"
    unknown = [p for p in re.findall(r"\{([^}]*)\}", text) if p not in vals]
    if unknown:
        return f"unknown placeholders {unknown[:3]}"
    if re.search(r"<[^>]*>|\[number\]|\bN\b|claim text|years of data|what the facts show|one practical change", text, re.I):
        return "template text left in"
    return None


def draft_update(claim: dict, verdict: dict, llm, ctx: dict | None = None, info: dict | None = None) -> str:
    vals, desc = facts_for(verdict)
    vals["PLAN"] = f"\"{claim.get('text', '')}\""
    fallback = ("The plan says {PLAN}. Data for {YEARS} shows "
                + ", ".join(f"{desc[k]}: {{{k}}}" for k in list(desc)[:3])
                + ". Suggested update: review this item against recent data.")
    note, why_not = None, "no LLM"
    if llm is not None:
        # Hide digits from the LLM so it cannot copy them; it must use placeholders.
        why = re.sub(r"-?\d[\d,.]*", "[number]", verdict.get("explanation", ""))
        user = to_json({"claim_type": claim.get("claim_type"), "why_outdated": why,
                        "placeholders": {"PLAN": "the plan's claim text", "YEARS": "years of data",
                                         **{k: re.sub(r"\d", "", d) for k, d in desc.items()}}})
        r = llm.chat([{"role": "system", "content": prompts.load("synthesizer")},
                      {"role": "user", "content": user}], None, agent="synthesizer",
                     prompt_version=prompts.version("synthesizer"), ctx=ctx)
        text = (r["content"] or "").strip().strip('"').replace('"{PLAN}"', "{PLAN}")
        why_not = check_draft(text, vals)
        if why_not is None:
            note = text
    if info is not None:
        info["source"] = "llm" if note else f"fallback ({why_not})"
        if not note and llm is not None:
            info["rejected_text"] = text[:400]  # kept so prompt problems can be seen
    return _PH.sub(lambda m: vals[m.group(1)], note or fallback)


def synthesize(claims: dict[str, dict], verdicts: list[dict], llm, stage: str, system: str, code: int) -> dict:
    res = {"census_code_2011": code, "stage": stage, "system": system, **score(verdicts)}
    drafts = []
    for v in verdicts:
        if adapters.in_label(v["label"]) == CONTRADICTED and v["claim_id"] in claims:
            if v.get("reused_from"):  # same evidence as an earlier claim: point to its draft
                drafts.append({"claim_id": v["claim_id"], "same_as": v["reused_from"]})
                continue
            ctx = {"code": code, "claim_id": v["claim_id"]}
            try:
                info: dict = {}
                text = draft_update(claims[v["claim_id"]], v, llm, ctx, info)
                drafts.append({"claim_id": v["claim_id"], "update": text, **info})
            except Exception as e:
                drafts.append({"claim_id": v["claim_id"], "update": None, "error": str(e)[:200]})
    res["draft_updates"] = drafts
    return res
