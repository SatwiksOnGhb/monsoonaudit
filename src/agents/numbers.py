"""Number helpers shared by the Verifier and Synthesizer (no LLM)."""
from __future__ import annotations

import json
import math
import numbers as _numbers
import re

_CITE = re.compile(r"\[?\b(c\d+)\b\]?")
_NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def strip_citations(text: str) -> str:
    return _CITE.sub(" ", text)


def numbers_in_text(text: str) -> list[float]:
    """All numbers in prose, ignoring call_id tags like [c3]."""
    out = []
    for m in _NUM.findall(strip_citations(text)):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def flatten_numbers(obj) -> list[float]:
    """Every number inside a JSON-like object, including numbers inside strings ("06-18")."""
    out: list[float] = []
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, _numbers.Number):  # also numpy int64/float64 from real tools
        f = float(obj)
        return [] if math.isnan(f) else [f]
    if isinstance(obj, str):
        return [float(m.replace(",", "")) for m in _NUM.findall(obj)]
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += flatten_numbers(k) if isinstance(k, _numbers.Number) or (isinstance(k, str) and k.isdigit()) else []
            out += flatten_numbers(v)
        return out
    if isinstance(obj, (list, tuple)):
        for v in obj:
            out += flatten_numbers(v)
    return out


def matches(x: float, allowed: list[float]) -> bool:
    """x matches if equal after rounding to 1 decimal, or if x is the rounded integer of a value.
    Sign is ignored ("fell by 12%" vs -12.0)."""
    ax = abs(x)
    for v in allowed:
        av = abs(v)
        if abs(ax - av) <= 0.051:  # same after rounding to 1 decimal
            return True
        if ax == int(ax) and math.floor(av + 0.5) == ax:  # whole-number rounding, half up (20.5 -> 21)
            return True
        if ax == int(ax) and math.floor(av) == ax:  # "about 20%" for 20.5
            return True
    return False


def round_struct(obj, nd: int = 1):
    """Round all numbers in a structure so two tool outputs can be compared."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, _numbers.Number):
        return round(float(obj), nd)
    if isinstance(obj, dict):
        return {str(k): round_struct(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_struct(v, nd) for v in obj]
    return obj


def compact(obj, max_items: int = 12):
    """Shrink long per-year series before showing them to an LLM (saves tokens)."""
    if isinstance(obj, dict):
        if len(obj) > max_items and all(isinstance(v, (int, float, str, type(None))) for v in obj.values()):
            keys = list(obj)
            return {"_note": f"{len(obj)} items; first and last shown",
                    **{str(k): obj[k] for k in keys[:3]}, **{str(k): obj[k] for k in keys[-3:]}}
        return {str(k): compact(v, max_items) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > max_items:
            return [compact(v, max_items) for v in obj[:max_items]] + [f"... {len(obj) - max_items} more"]
        return [compact(v, max_items) for v in obj]
    return obj


def to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
