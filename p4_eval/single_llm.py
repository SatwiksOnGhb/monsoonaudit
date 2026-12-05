"""E2 baseline: one LLM call per claim, given the SAME evidence the agents use.

    python -m p4_eval.single_llm p4_work/eval_claims.csv p4_work/evidence.jsonl p4_work/preds_E2.csv

Model, URL, temperature and thinking settings are read from the agents'
config/llm.yaml, so E2 uses exactly the same LLM setup as E3/E4.

evidence.jsonl: one line per claim
    {"claim_id": "E001", "evidence": [{"id": "c1", "tool": "compare_periods", "output": {...}}, ...]}
Use the evidence the Investigator gathered (or the standard calls per claim
type) so E2 and E3/E4 see identical data. Only the reasoning setup differs.
"""
from __future__ import annotations

import argparse
import json
import re
import time

import pandas as pd

from .schemas import normalize_label

PROMPT = """You check one claim from an Indian District Agriculture Contingency Plan.
Use ONLY the evidence below. Do not use outside knowledge.

Claim ({claim_type}, district {district}): "{claim_text}"

Evidence:
{evidence}

Decision rules:
{rules}

Reply with JSON only:
{{"label": "SUPPORTED" | "CONTRADICTED" | "INSUFFICIENT",
  "reason": "plan_figure" | "recent_data" | null,
  "cited_ids": ["c1", ...],
  "explanation": "one or two sentences"}}"""


def build_prompt(row: dict, evidence: list, rules: str) -> str:
    ev = "\n".join(f"[{e['id']}] {e.get('tool', '')}: {json.dumps(e.get('output'), ensure_ascii=False)}"
                   for e in evidence) or "(none)"
    return PROMPT.format(claim_type=row.get("claim_type", ""), district=row.get("district", ""),
                         claim_text=row.get("claim_text", ""), evidence=ev, rules=rules)


def parse_reply(text: str, valid_ids) -> dict:
    """Parse the model's JSON; invalid replies become INSUFFICIENT (and are flagged)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # qwen3 thinking blocks
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        label = normalize_label(d["label"])
        cited = [c for c in d.get("cited_ids", []) if isinstance(c, str)]
        return {"label": label, "reason": d.get("reason"), "cited_ids": ";".join(cited),
                "citations_valid": int(bool(cited) and all(c in valid_ids for c in cited)),
                "parse_error": 0, "explanation": str(d.get("explanation") or "")}
    except Exception:
        return {"label": "INSUFFICIENT", "reason": None, "cited_ids": "",
                "citations_valid": 0, "parse_error": 1, "explanation": ""}


def run(claims: pd.DataFrame, evidence: dict, client, model: str, rules: str,
        id_col="claim_id", run_id=0, temperature=0.0, extra=None, no_think=False) -> pd.DataFrame:
    rows = []
    for row in claims.to_dict("records"):
        cid = str(row[id_col])
        ev = evidence.get(cid, [])
        t0 = time.time()
        content = build_prompt(row, ev, rules) + ("\n/no_think" if no_think else "")
        resp = client.chat.completions.create(
            model=model, temperature=temperature,
            messages=[{"role": "user", "content": content}], **(extra or {}))
        out = parse_reply(resp.choices[0].message.content, {e["id"] for e in ev})
        rows.append({"system": "E2_single_llm", "claim_id": cid, "run_id": run_id,
                     "latency_s": round(time.time() - t0, 2), **out})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("claims")
    ap.add_argument("evidence")
    ap.add_argument("out")
    ap.add_argument("--rules", default="contracts/decision_rules.md")
    ap.add_argument("--llm-config", default="config/llm.yaml",
                    help="the agents' LLM config, so E2 uses the same model and settings")
    ap.add_argument("--run-id", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None, help="override (e.g. 0.7 for repeat runs)")
    ap.add_argument("--only", help="optional CSV of claim_ids to run (e.g. the frozen test split)")
    a = ap.parse_args(argv)
    import os

    import yaml
    from openai import OpenAI  # same library the agents use
    cfg = yaml.safe_load(open(a.llm_config, encoding="utf-8"))
    key = os.environ.get(cfg.get("api_key_env", "LLM_API_KEY"), "") or "none"
    client = OpenAI(base_url=cfg.get("base_url"), api_key=key, timeout=cfg.get("timeout", 120),
                    max_retries=cfg.get("max_retries", 4))
    no_think = bool(cfg.get("no_think", False))
    extra = {"max_tokens": cfg.get("max_tokens", 1500)}
    if no_think:
        extra["reasoning_effort"] = "none"  # what Ollama honours, as in src/agents/llm_client.py
    temperature = cfg.get("temperature", 0) if a.temperature is None else a.temperature
    claims = pd.read_csv(a.claims, dtype=str)
    if a.only:
        keep = set(pd.read_csv(a.only, dtype=str)["claim_id"])
        claims = claims[claims["claim_id"].isin(keep)]
    evidence = {}
    with open(a.evidence, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            evidence[str(d["claim_id"])] = d["evidence"]
    with open(a.rules, encoding="utf-8") as f:
        rules = f.read()
    out = run(claims, evidence, client, cfg["model"], rules, run_id=a.run_id,
              temperature=temperature, extra=extra, no_think=no_think)
    out.to_csv(a.out, index=False)
    print(out["label"].value_counts().to_string(), "\nparse errors:", int(out["parse_error"].sum()))


if __name__ == "__main__":
    main()
