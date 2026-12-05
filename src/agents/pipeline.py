"""One claim through Investigator -> Judge -> Verifier, with up to 2 send-backs."""
from __future__ import annotations

import time

from . import adapters, prompts
from .contracts import CONTRADICTED, MAX_RETRIES, NEE, Verdict
from .investigator import investigate
from .judge import has_any_value, judge
from .verifier import verify


def check_claim(claim: dict, llm, rules: str, system: str, use_verifier: bool = True,
                use_rule_check: bool = True) -> Verdict:
    t0 = time.time()
    if claim.get("check_status") == "nee_by_rule":  # Person 3: not_enough_evidence by definition, no LLM needed
        return Verdict(claim_id=claim["claim_id"], census_code_2011=int(claim["census_code_2011"]), system=system,
                       label=adapters.out_label(NEE), evidence=[], verifier="skipped", rounds=0,
                       explanation="not_enough_evidence by rule (check_status nee_by_rule).",
                       check_status="nee_by_rule", eval_id=claim.get("eval_id"), seconds=round(time.time() - t0, 2),
                       prompt_versions={a: prompts.version(a) for a in prompts.VERSIONS})
    ctx = {"code": claim["census_code_2011"], "claim_id": claim["claim_id"]}
    feedback, next_id = None, 1
    status, rounds = "skipped", 0
    judge_errors, rule_checks = [], []

    for rounds in range(1, MAX_RETRIES + 2):  # first try + 2 send-backs
        evidence = investigate(claim, llm, feedback, ctx, start_id=next_id)
        next_id += len(evidence)  # keep call_ids unique across rounds
        j = judge(claim, evidence, llm, rules, ctx, feedback=feedback)
        judge_errors += [{"round": rounds, **e} for e in j.errors]
        if not use_verifier:
            break
        if not has_any_value(evidence):  # no data -> NEE by rule; nothing to verify
            status = "passed"
            break
        recs: list = []
        ok, reason = verify(claim, j, evidence, llm, rules, ctx, use_rule_check=use_rule_check, record=recs)
        rule_checks += [{"round": rounds, **r} for r in recs]
        if ok:
            status = "passed"
            break
        feedback = reason
    else:
        status = "disputed"
        j = j.model_copy(update={"label": NEE,
                                 "explanation": f"Verifier disputed the label after {MAX_RETRIES} retries. "
                                                f"Last reason: {feedback}"[:600]})

    return Verdict(claim_id=claim["claim_id"], census_code_2011=int(claim["census_code_2011"]),
                   system=system, label=adapters.out_label(j.label), evidence=evidence,
                   explanation=j.explanation, verifier=status, rounds=rounds,
                   cited_call_ids=j.cited_call_ids,
                   prompt_versions={a: prompts.version(a) for a in prompts.VERSIONS},
                   judge_errors=judge_errors, rule_checks=rule_checks,
                   reason=j.reason if j.label == CONTRADICTED else None,
                   check_status=claim.get("check_status"), eval_id=claim.get("eval_id"),
                   seconds=round(time.time() - t0, 2))


def error_verdict(claim: dict, system: str, err: Exception) -> Verdict:
    return Verdict(claim_id=claim["claim_id"], census_code_2011=int(claim["census_code_2011"]), system=system,
                   label=adapters.out_label(NEE), evidence=[], explanation=f"Run error: {type(err).__name__}: {err}"[:500],
                   verifier="error", rounds=0)
