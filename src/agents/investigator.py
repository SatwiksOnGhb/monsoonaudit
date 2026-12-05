"""Investigator: the LLM chooses tools for one claim (max 6 calls). Code runs the tools."""
from __future__ import annotations

import json

from . import adapters, prompts
from .contracts import INVESTIGATOR_GUIDE, MAX_TOOL_CALLS, claim_view, tools_for
from .numbers import compact, to_json

MAX_TURNS = 8  # LLM turns, to stop endless chatting
NUDGE = ("You made no tool call. Call the tools the guide lists for this claim type now "
         "(use the tool-calling format, not text).")


def default_calls(claim: dict) -> list[tuple[str, dict]]:
    """The guide's standard calls for a claim type. Used only if the LLM makes no tool call even after a nudge."""
    from .contracts import rain_measure
    t, p = claim.get("claim_type"), claim.get("params") or {}
    old, rec = [1981, 2010], [2011, 2025]
    season = p.get("season") or "Kharif"
    if t == "rainfall_normal":
        return [("compare_periods", {"measure": rain_measure(p) or "seasonal_rainfall", "old": old, "recent": rec})]
    if t == "onset_normal":
        return [("compare_periods", {"measure": "onset_day", "old": old, "recent": rec})]
    if t == "normal_crop":
        return [("top_crops", {"first_year": 2020, "last_year": 2022, "season": season}),
                ("crop_area_change", {"crop": p.get("crop"), "season": season})]
    if t == "sowing_window":
        return [("monsoon_onset", {"first_year": 2011, "last_year": 2025})]
    if t == "recommended_action":
        c = p.get("recommended_crop")
        return [("top_crops", {"first_year": 2020, "last_year": 2022, "season": "Kharif"}),
                ("crop_area_change", {"crop": c, "season": "Kharif"}),
                ("drought_shift", {"crop": c, "season": "Kharif"})]
    return []


def _allowed_args(spec: dict) -> set[str]:
    return set(spec["function"]["parameters"].get("properties", {}))


def investigate(claim: dict, llm, feedback: str | None = None, ctx: dict | None = None,
                start_id: int = 1) -> list[dict]:
    """Returns evidence: list of tool outputs, each with a short call_id (c1, c2, ...)."""
    code = int(claim["census_code_2011"])
    specs = tools_for(claim.get("claim_type", ""))
    by_name = {s["function"]["name"]: s for s in specs}
    user = "Claim to test:\n" + to_json(claim_view(claim))
    if feedback:
        user += ("\n\nA previous attempt was rejected by the Verifier for this reason:\n" + feedback +
                 "\nGather the evidence again, fixing this problem.")
    messages = [{"role": "system", "content": prompts.load("investigator", guide=INVESTIGATOR_GUIDE)},
                {"role": "user", "content": user}]
    evidence: list[dict] = []
    done: dict[str, str] = {}  # (tool + args) -> call_id, so repeats are not run again
    n = start_id
    nudged = False

    for _ in range(MAX_TURNS):
        r = llm.chat(messages, specs, agent="investigator",
                     prompt_version=prompts.version("investigator"), ctx=ctx)
        calls = r["tool_calls"]
        if not calls and not evidence and not nudged:  # replied in text without gathering anything
            nudged = True
            messages += [{"role": "assistant", "content": r["content"] or ""}, {"role": "user", "content": NUDGE}]
            continue
        if not calls:
            break
        messages.append({"role": "assistant", "content": r["content"] or None, "tool_calls": [
            {"id": c["id"], "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in calls]})
        for c in calls:
            if len(evidence) >= MAX_TOOL_CALLS:
                result = {"error": "tool-call budget used up; stop and reply done"}
            elif c["name"] not in by_name:
                result = {"error": f"tool {c['name']} is not available for this claim type"}
            else:
                # keep only the arguments the tool declares; code fills the district, never the LLM
                args = {k: v for k, v in (c["arguments"] or {}).items() if k in _allowed_args(by_name[c["name"]])}
                args["code"] = code
                key = c["name"] + json.dumps(args, sort_keys=True, default=str)
                if key in done:
                    result = {"note": f"same call already made as {done[key]}; use that result"}
                else:
                    cid = f"c{n}"
                    n += 1
                    try:
                        out = adapters.call_tool(c["name"], args)
                    except Exception as e:  # tool bug -> recorded as missing evidence
                        out = {"tool": c["name"], "args": args, "value": None, "error": f"{type(e).__name__}: {e}"}
                    out = {**out, "call_id": cid, "tool": c["name"], "args": args}
                    evidence.append(out)
                    done[key] = cid
                    result = compact(out)
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": to_json(result)})
        if len(evidence) >= MAX_TOOL_CALLS:
            break
    if not evidence:  # still nothing after the nudge: run the guide's standard calls (recorded as auto)
        for name, a in default_calls(claim):
            if name not in by_name:
                continue
            args = {**a, "code": code}
            try:
                out = adapters.call_tool(name, args)
            except Exception as e:
                out = {"tool": name, "args": args, "value": None, "error": f"{type(e).__name__}: {e}"}
            evidence.append({**out, "call_id": f"c{n}", "tool": name, "args": args, "auto": True})
            n += 1
    return evidence
