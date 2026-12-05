"""Judge: labels one claim from tool evidence. Output checked with Pydantic."""
from __future__ import annotations

from pydantic import ValidationError

from . import prompts
from .contracts import NEE, JudgeOutput, claim_view
from .llm_client import parse_json
from .numbers import compact, numbers_in_text, to_json


def has_any_value(evidence: list[dict]) -> bool:
    return any(e.get("value") not in (None, {}, []) for e in evidence)


def judge(claim: dict, evidence: list[dict], llm, rules: str, ctx: dict | None = None,
          feedback: str | None = None) -> JudgeOutput:
    # Missing data always gives not_enough_evidence: no LLM call needed.
    if not has_any_value(evidence):
        return JudgeOutput(label=NEE, explanation="No tool returned a value for this claim.", cited_call_ids=[])

    ids = sorted({e["call_id"] for e in evidence}, key=lambda c: int(c[1:]) if c[1:].isdigit() else 0)
    payload = {"claim": claim_view(claim), "tool_outputs": [compact(e) for e in evidence],
               "valid_call_ids": ids}
    if feedback:  # the Verifier's reason from the last round, so the Judge can correct itself
        payload["previous_label_rejected_because"] = feedback
    messages = [{"role": "system", "content": prompts.load("judge", rules=rules)},
                {"role": "user", "content": to_json(payload)}]
    errors: list[dict] = []

    for attempt in range(2):
        r = llm.chat(messages, None, agent="judge", prompt_version=prompts.version("judge"), ctx=ctx)
        try:
            data = parse_json(r["content"])
            if isinstance(data, dict):
                data.pop("errors", None)  # code-only field
            out = JudgeOutput(**data)
            bad = [c for c in out.cited_call_ids if c not in ids]
            if bad:
                raise ValueError(f"cited unknown call_ids {bad}")
            if numbers_in_text(out.explanation) and not out.cited_call_ids:
                raise ValueError("explanation has numbers but cites no call_id")
            out.errors = errors
            return out
        except (ValueError, ValidationError, TypeError) as e:
            errors.append({"attempt": attempt + 1, "error": f"{type(e).__name__}: {e}"[:600],
                           "raw": str(r.get("content", ""))[:1500]})
            messages += [{"role": "assistant", "content": r["content"]},
                         {"role": "user", "content": f"Invalid output: {e}. Valid call_ids are {ids}; cite only "
                                                     "these, next to every number. Reply with valid JSON only."}]
    return JudgeOutput(label=NEE, explanation="Judge output was invalid twice.", cited_call_ids=[], errors=errors)
