"""Verifier: (1) code re-runs cited tools and checks every number; (2) code applies the decision rules
(rule_check.py) and sends the claim back if the Judge's label differs; (3) the LLM checks the rule logic
only where code cannot decide."""
from __future__ import annotations

from pydantic import ValidationError

from . import adapters, prompts
from .rule_check import acceptable_reasons, rule_label
from .contracts import RULE_NUMBERS, JudgeOutput, VerifierLLMOutput, claim_view
from .llm_client import parse_json
from .numbers import compact, flatten_numbers, matches, numbers_in_text, round_struct, to_json


def derived_numbers(view: dict, cited: list[dict]) -> list[float]:
    """Numbers the rules themselves ask for: the plan figure's gap from the 1981-2010 value
    (mm or days, and %), and the plan onset week's distance from the old median onset."""
    out: list[float] = []
    plan = view.get("plan_value")
    s, e = view.get("plan_onset_start_doy"), view.get("plan_onset_end_doy")
    for ev in cited:
        v = ev.get("value") if isinstance(ev.get("value"), dict) else {}
        old = v.get("old_mean")
        if plan is not None and old:
            gap = abs(plan - old)
            out += [round(gap, 1), round(100 * gap / old, 1), round(100 * (plan - old) / old, 1)]
        med = v.get("old_median")
        if s and e and med is not None:
            out += [max(0.0, s - med, med - e), abs(med - s), abs(med - e)]
    return out


def allowed_numbers(claim: dict, cited: list[dict]) -> list[float]:
    nums = list(RULE_NUMBERS)
    view = claim_view(claim)
    nums += derived_numbers(view, cited)
    nums += flatten_numbers(view.get("params", {})) + flatten_numbers(view.get("text", ""))
    nums += flatten_numbers({k: v for k, v in view.items() if k.endswith("_doy")})
    for e in cited:
        nums += flatten_numbers(e.get("value")) + flatten_numbers(e.get("args")) + flatten_numbers(e.get("years"))
    return nums


def code_check(claim: dict, j: JudgeOutput, evidence: list[dict], rerun: bool = True,
               rules: str = "") -> tuple[bool, str]:
    by_id = {e["call_id"]: e for e in evidence}
    cited = [by_id[c] for c in j.cited_call_ids if c in by_id]
    missing = [c for c in j.cited_call_ids if c not in by_id]
    if missing:
        return False, f"Explanation cites call_ids that do not exist: {missing}."

    # 1. Re-run each cited call with the same inputs; values must match after rounding to 1 decimal.
    if rerun:
        for e in cited:
            try:
                again = adapters.call_tool(e["tool"], dict(e["args"]))
            except Exception as ex:
                return False, f"Re-running {e['call_id']} ({e['tool']}) failed: {ex}."
            if round_struct(again.get("value")) != round_struct(e.get("value")):
                return False, f"Re-running {e['call_id']} ({e['tool']}) gave a different value."

    # 2. Every number in the explanation must come from a cited output, the claim, or a rule threshold.
    allowed = allowed_numbers(claim, cited) + flatten_numbers(rules)  # rule years/thresholds may be quoted
    bad = [x for x in numbers_in_text(j.explanation) if not matches(x, allowed)]
    if bad:
        return False, (f"Numbers {bad} in the explanation do not match any cited tool output. "
                       "Only use numbers copied from tool outputs, with their call_id.")
    return True, ""


def llm_check(claim: dict, j: JudgeOutput, evidence: list[dict], llm, rules: str,
              ctx: dict | None = None) -> tuple[bool, str]:
    payload = {"claim": claim_view(claim),
               "tool_outputs": [compact(e) for e in evidence],
               "judge": j.model_dump()}
    messages = [{"role": "system", "content": prompts.load("verifier", rules=rules)},
                {"role": "user", "content": to_json(payload)}]
    r = llm.chat(messages, None, agent="verifier", prompt_version=prompts.version("verifier"), ctx=ctx)
    try:
        v = VerifierLLMOutput(**parse_json(r["content"]))
    except (ValueError, ValidationError):
        return False, "Verifier could not read its own check; please re-check the evidence and label."
    return v.follows_rule, v.reason


def code_rule_check(claim: dict, j: JudgeOutput, evidence: list[dict]) -> tuple[bool | None, str, dict]:
    """(ok, reason, record). ok is None when code cannot decide this claim."""
    want, why = rule_label(claim, evidence)
    rec = {"judge": j.label, "rules": want, "why": why}
    if want is None:
        return None, why, rec
    if want == j.label:
        if want == "contradicted":
            ok_reasons = acceptable_reasons(claim, evidence)
            rec.update(judge_reason=j.reason, rule_reasons=sorted(ok_reasons))
            if ok_reasons and j.reason not in ok_reasons:
                return False, (f"Code rule check: the label is right but the reason should be "
                               f"{' or '.join(sorted(ok_reasons))}, not {j.reason}: plan_figure = the plan's own "
                               f"number is wrong, recent_data = what the data shows now contradicts it."), rec
        return True, "", rec
    return False, (f"Code rule check: the decision rules give \"{want}\", not \"{j.label}\", "
                   f"because {why}."), rec


def verify(claim, j, evidence, llm, rules, ctx=None, use_rule_check: bool = True,
           record: list | None = None) -> tuple[bool, str]:
    ok, reason = code_check(claim, j, evidence, rules=rules)
    if not ok:
        return ok, "Number check failed: " + reason
    if use_rule_check:
        ok, reason, rec = code_rule_check(claim, j, evidence)
        if record is not None:
            record.append(rec)
        if ok is False:
            return False, reason
        if ok is True:  # code decided and agrees: no LLM check needed
            return True, ""
    ok, reason = llm_check(claim, j, evidence, llm, rules, ctx)
    return ok, ("" if ok else "Rule check failed: " + reason)
