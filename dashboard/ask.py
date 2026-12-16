"""Ask a question about one district. No Streamlit in this file, so it can be tested with a fake LLM.

How it works: the district's own audit data (verdicts, the Judge's explanations, rainfall figures) is written out as plain text.
The LLM may answer only from that text. Afterwards, code checks every number in the answer against the numbers in the text;
numbers that cannot be found there are reported, so a made-up figure never passes silently.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MAX_CLAIMS = 15          # keep the prompt small (model context is 8192 tokens)
MAX_EXPLANATION = 250    # characters of the Judge's explanation per claim
MAX_QUESTION = 300

SYSTEM = (
    "You answer questions about ONE district's farming contingency plan audit.\n"
    "Use ONLY the DATA below. Do not use outside knowledge and do not give farming advice of your own.\n"
    "If the DATA does not contain the answer, say exactly: \"The audit data does not say.\"\n"
    "Answer in at most 5 short sentences, in simple words. Every number you write must appear in the DATA.\n"
    "When you use a claim, say briefly what it says in plain words and add its id in square brackets, for example "
    "\"the summer rainfall figure [c2]\". Never answer with ids alone. Mention at most 5 claims.\n"
    "\"Out of date\" means contradicted, \"still holds\" means supported, \"can't tell\" means not enough evidence. "
    "When asked which claims are out of date, still hold or cannot be told, list the matching claims in the DATA with their reason.\n"
)

LABELS = {"supported": "supported (still holds)", "contradicted": "contradicted (out of date)",
          "not_enough_evidence": "not enough evidence (can't tell)"}


def _clip(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def build_context(district: str, code, claims, explanations: dict, rain: dict | None, drafts=None) -> tuple[str, dict]:
    """Plain-text DATA block, and a map of short ids -> claim_id (so the page can show which claims were used).

    claims: DataFrame with columns claim_id, claim_type, statement, crop_variant, label, page, verifier.
    explanations: {claim_id: explanation text}. rain: dict from calc.rainfall_summary or None.
    """
    lines = [f"District: {district} (census code {code})"]
    n = len(claims)
    counts = {k: int((claims["label"] == k).sum()) for k in LABELS}
    lines.append(f"Verdicts: {n} in total; {counts['supported']} supported (still holds), {counts['contradicted']} contradicted "
                 f"(out of date), {counts['not_enough_evidence']} not enough evidence (can't tell).")
    if rain and rain.get("old_mean") is not None and rain.get("recent_mean") is not None:
        ch = rain.get("change_pct")
        lines.append(f"June-September rainfall: 1981-2010 mean {rain['old_mean']:.0f} mm; 2011-2025 mean {rain['recent_mean']:.0f} mm"
                     + (f"; change {ch:+.1f}%" if ch is not None else "") + ".")
        dy = rain.get("deficient_years") or []
        lines.append("Recent years below 80% of the 1981-2010 mean: " + (", ".join(str(y) for y in dy) if dy else "none") + ".")
    else:
        lines.append("Rainfall figures: not available.")
    head = list(lines[1:])
    ids = {}
    lines.append("Claims:")
    # out-of-date claims first: they are what people ask about, and only MAX_CLAIMS fit in the prompt
    order = {"contradicted": 0, "supported": 1, "not_enough_evidence": 2}
    claims = claims.assign(_o=claims["label"].map(order).fillna(3)).sort_values("_o", kind="stable")
    for k, r in enumerate(claims.head(MAX_CLAIMS).itertuples(), start=1):
        cid = f"c{k}"
        ids[cid] = r.claim_id
        crop = f" [{r.crop_variant}]" if getattr(r, "crop_variant", "") else ""
        # the Judge's [c1]-style tags point at tool calls, not at the claim ids used here: drop them so the model is not confused
        exp = _clip(re.sub(r"\s*\[c\d+\]", "", str(explanations.get(r.claim_id, "") or "")), MAX_EXPLANATION)
        lines.append(f"[{cid}] ({r.claim_type}, page {r.page}) \"{_clip(r.statement, 300)}\"{crop} -> {LABELS.get(r.label, r.label)}"
                     f"; verifier: {r.verifier or 'n/a'}" + (f"; reason: {exp}" if exp else ""))
    if n > MAX_CLAIMS:
        lines.append(f"({n - MAX_CLAIMS} more claims not shown.)")
    # repeat the district facts at the end: if the model's context window cuts the start of a long prompt, they are still there
    lines.append("Summary: " + " ".join(head))
    return "\n".join(lines), ids


def check_numbers(answer: str, data_text: str, question: str = "") -> list[float]:
    """Numbers in the answer that appear nowhere in the data or the question."""
    sys.path.insert(0, str(ROOT))
    from src.agents.numbers import matches, numbers_in_text
    allowed = numbers_in_text(data_text) + numbers_in_text(question)
    # claim ids like [c3] are stripped by numbers_in_text; page numbers and counts are already in the data text
    return [x for x in numbers_in_text(answer) if not matches(x, allowed)]


def ask(question: str, data_text: str, llm) -> dict:
    """Returns {"answer": str, "unmatched": [numbers], "error": str|None}. Never raises on LLM trouble."""
    q = _clip(question, MAX_QUESTION)
    if not q.strip():
        return {"answer": "", "unmatched": [], "error": "Type a question first."}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"DATA\n{data_text}\n\nQUESTION\n{q}"}]
    try:
        r = llm.chat(messages, None, agent="ask_district", prompt_version="ask_v1")
    except Exception as e:  # Ollama not running, timeout, etc.
        return {"answer": "", "unmatched": [], "error": f"The language model could not be reached ({type(e).__name__}). Is Ollama running?"}
    answer = (r.get("content") or "").strip()
    if not answer:
        return {"answer": "", "unmatched": [], "error": "The model returned an empty answer."}
    return {"answer": answer, "unmatched": check_numbers(answer, data_text, q), "error": None}


def cited_ids(answer: str, ids: dict) -> list[str]:
    """claim_ids that the answer refers to as [c1], [c2]..."""
    return [ids[c] for c in dict.fromkeys(re.findall(r"\bc\d+\b", answer)) if c in ids]


def get_llm():
    """The model for the question box.

    Default: the audit's own model and settings (config/llm.yaml, local Ollama).
    Override with environment variables (on Streamlit Cloud: put them in the app's Secrets, never in git):
      ASK_MODEL     e.g. qwen/qwen3-32b (Groq) or qwen3:8b (faster local Ollama)
      ASK_BASE_URL  e.g. https://api.groq.com/openai/v1  (default: the base_url in config/llm.yaml)
      ASK_API_KEY   the provider's key (Groq: gsk_...); not needed for Ollama
    Import is lazy so the dashboard starts without the OpenAI SDK."""
    import os
    sys.path.insert(0, str(ROOT))
    from src.agents.llm_client import OpenAICompatLLM, load_llm
    model = os.environ.get("ASK_MODEL", "").strip()
    if not model:
        return load_llm(ROOT / "config" / "llm.yaml")
    import yaml
    path = ROOT / "config" / "llm.yaml"
    base = yaml.safe_load(path.read_text()) if path.exists() else {}
    cfg = {"model": model, "base_url": os.environ.get("ASK_BASE_URL", "").strip() or base.get("base_url"),
           "api_key_env": "ASK_API_KEY", "timeout": 90, "max_retries": 2,
           # only Qwen3 models take the "skip thinking" switch; other providers' models (Llama, GPT-OSS) reject it
           "no_think": "qwen" in model.lower(),
           "temperature": 0, "max_tokens": 600}
    return OpenAICompatLLM(cfg)
