"""LLM access for the agents, with logging of every call.

Uses any OpenAI-compatible chat API (Groq, Gemini's OpenAI endpoint, OpenRouter, Ollama, OpenAI).
Settings come from config/llm.yaml. If the team's src/common/llm.py has a different interface,
only this file needs changing: agents call `llm.chat(messages, tools, agent=..., ctx=...)`.
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Callable

import yaml

LOG_FIELDS = ["time", "stage", "system", "census_code_2011", "claim_id", "agent", "prompt_version",
              "model", "input_tokens", "output_tokens", "seconds", "ok"]


class LLMLogger:
    def __init__(self, path: Path | None, stage: str = "", system: str = ""):
        self.path, self.stage, self.system = path, stage, system
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with path.open("w", newline="") as f:
                    csv.writer(f).writerow(LOG_FIELDS)

    def log(self, **row):
        if not self.path:
            return
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": self.stage, "system": self.system, **row}
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, LOG_FIELDS, extrasaction="ignore").writerow(row)


class BaseLLM:
    model = "unknown"
    logger: LLMLogger | None = None

    def _call(self, messages, tools):  # -> (content, tool_calls, in_tok, out_tok)
        raise NotImplementedError

    def chat(self, messages: list[dict], tools: list[dict] | None = None, *, agent: str,
             prompt_version: str = "", ctx: dict | None = None) -> dict:
        ctx = ctx or {}
        t0 = time.time()
        ok = True
        try:
            content, tool_calls, it, ot = self._call(messages, tools)
        except Exception:
            ok = False
            it = ot = 0
            raise
        finally:
            if self.logger:
                self.logger.log(census_code_2011=ctx.get("code"), claim_id=ctx.get("claim_id"), agent=agent,
                                prompt_version=prompt_version, model=self.model,
                                input_tokens=it if ok else 0, output_tokens=ot if ok else 0,
                                seconds=round(time.time() - t0, 3), ok=ok)
        return {"content": content or "", "tool_calls": tool_calls}


class OpenAICompatLLM(BaseLLM):
    def __init__(self, cfg: dict):
        from openai import OpenAI  # lazy import so tests need no SDK

        key = os.environ.get(cfg.get("api_key_env", "LLM_API_KEY"), "")
        self.client = OpenAI(base_url=cfg.get("base_url") or None, api_key=key or "none",
                             timeout=cfg.get("timeout", 120), max_retries=cfg.get("max_retries", 4))
        self.model = cfg["model"]
        self.temperature = cfg.get("temperature", 0)
        self.max_tokens = cfg.get("max_tokens", 1500)
        self.sleep_between = cfg.get("sleep_between_calls", 0)  # for free-tier rate limits
        self.no_think = bool(cfg.get("no_think", False))  # Qwen3: turn off the <think> section

    def _call(self, messages, tools):
        if self.no_think:
            messages = add_no_think(messages)
        kw = dict(model=self.model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens)
        if self.no_think:
            # Ollama's OpenAI endpoint ignores "think": false and '/no_think'; this is what it honours
            # (tested on Ollama 0.40.15 + qwen3:8b, 9 Nov 2026)
            kw["reasoning_effort"] = "none"
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        if self.sleep_between:
            time.sleep(self.sleep_between)
        r = self.client.chat.completions.create(**kw)
        m = r.choices[0].message
        calls = []
        for tc in (m.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_bad_json": tc.function.arguments}
            calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
        u = r.usage
        return (strip_think(m.content), calls, getattr(u, "prompt_tokens", 0) if u else 0,
                getattr(u, "completion_tokens", 0) if u else 0)


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str | None) -> str | None:
    """Remove reasoning sections (<think>...</think>) that Qwen3-style models put before the answer.
    An unclosed <think> (cut off by max_tokens) removes everything after it."""
    if not text:
        return text
    text = _THINK.sub("", text)
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


def add_no_think(messages: list[dict]) -> list[dict]:
    """Qwen3 soft switch: '/no_think' in the system prompt skips the thinking section."""
    out = [dict(m) for m in messages]
    for m in out:
        if m["role"] == "system":
            if "/no_think" not in (m.get("content") or ""):
                m["content"] = (m.get("content") or "") + "\n/no_think"
            return out
    return [{"role": "system", "content": "/no_think"}] + out


class FakeLLM(BaseLLM):
    """For tests: `responder(agent, messages, tools) -> {"content": str, "tool_calls": [...]}`."""

    model = "fake"

    def __init__(self, responder: Callable):
        self.responder = responder

    def _call(self, messages, tools):
        r = self.responder(self._agent, messages, tools)
        return r.get("content", ""), r.get("tool_calls", []), 0, 0

    def chat(self, messages, tools=None, *, agent, prompt_version="", ctx=None):
        self._agent = agent
        return super().chat(messages, tools, agent=agent, prompt_version=prompt_version, ctx=ctx)


def load_llm(config_path: Path = Path("config/llm.yaml")) -> BaseLLM:
    cfg = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    if not cfg.get("model"):
        raise SystemExit(f"Set 'model' (and base_url, api_key_env) in {config_path}")
    return OpenAICompatLLM(cfg)


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply (handles ```json fences)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            return json.loads(text[start:i + 1])
    raise ValueError("unclosed JSON object")
