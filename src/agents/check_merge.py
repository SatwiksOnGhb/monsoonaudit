"""Merge-day check: does the team's code match the names in adapters.py?

DATA_BACKEND=postgres python -m src.agents.check_merge --district 577
Prints OK or a FIX line for each item. Fix the FIX lines in src/agents/adapters.py.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

from . import adapters
from .contracts import TOOL_SPECS
from .numbers import flatten_numbers

SAMPLE_ARGS = {
    "seasonal_rainfall": {"first_year": 2011, "last_year": 2025},
    "annual_rainfall": {"first_year": 2011, "last_year": 2025},
    "monsoon_onset": {"first_year": 2011, "last_year": 2025},
    "dry_spells": {"first_year": 2011, "last_year": 2025, "min_days": 7},
    "heavy_rain_days": {"first_year": 2011, "last_year": 2025},
    "deficient_years": {},
    "top_crops": {"first_year": 2020, "last_year": 2022, "season": "Kharif"},
    "crop_area_change": {"crop": "Rice", "season": "Kharif"},
    "crop_trend": {"crop": "Rice", "season": "Kharif"},
    "drought_shift": {"crop": "Rice", "season": "Kharif"},
    "compare_periods": {"measure": "seasonal_rainfall", "old": [1981, 2010], "recent": [2011, 2025]},
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", type=int, default=577)
    ap.add_argument("--stage", default="pilot")
    a = ap.parse_args(argv)
    fixes = 0

    def ok(msg): print("OK   ", msg)

    def fix(msg):
        nonlocal fixes
        fixes += 1
        print("FIX  ", msg)

    # Tools
    os.environ.setdefault("AGENT_TOOLS", "real")
    try:
        importlib.import_module(adapters.REGISTRY_MODULE)
        ok(f"registry module {adapters.REGISTRY_MODULE}")
    except ImportError as e:
        fix(f"REGISTRY_MODULE: cannot import {adapters.REGISTRY_MODULE} ({e})")
    for spec in TOOL_SPECS:
        name = spec["function"]["name"]
        args = {**SAMPLE_ARGS[name], "code": a.district}
        try:
            out = adapters.call_tool(name, args)
            missing = [k for k in ("value",) if k not in out]
            if missing:
                fix(f"{name}: output has no {missing}; keys are {list(out)} (map them in call_tool)")
            elif out["value"] is None:
                ok(f"{name}: ran, value is empty (fine if no data) {json.dumps(out)[:120]}")
            else:
                ok(f"{name}: {len(flatten_numbers(out['value']))} numbers in value")
        except TypeError as e:
            fix(f"{name}: wrong argument names? {e} -> check ARG_MAP / PERIOD_AS / REGISTRY_FUNC signature")
        except Exception as e:
            fix(f"{name}: {type(e).__name__}: {e} -> check TOOL_MAP or tell Person 2")

    # Districts
    try:
        codes = adapters.list_districts(a.stage)
        ok(f"list_districts({a.stage}) -> {len(codes)} districts")
    except BaseException as e:
        fix(f"list_districts: {e}")

    # Claims and paths
    p = Path(adapters.PATHS["claims"]) / f"{a.district}.jsonl"
    if p.exists():
        row = json.loads(p.read_text().splitlines()[0])
        need = {"claim_id", "census_code_2011", "claim_type", "text", "params"}
        miss = need - set(row)
        (fix if miss else ok)(f"claims file {p}: missing keys {miss}" if miss else f"claims file {p}")
    else:
        fix(f"PATHS['claims']: {p} not found")
    for k in ("claims_planted", "rules"):
        (ok if Path(adapters.PATHS[k]).exists() else fix)(f"PATHS['{k}'] = {adapters.PATHS[k]}")

    # Labels
    lab_file = Path("contracts/verdict.schema.json")
    if lab_file.exists():
        text = lab_file.read_text()
        bad = [l for l in adapters.LABEL_MAP.values() if l not in text]
        (fix if bad else ok)(f"LABEL_MAP: {bad} not in {lab_file}" if bad else "labels match verdict schema")
    else:
        print("SKIP  labels: no contracts/verdict.schema.json; confirm LABEL_MAP with Person 5")

    print(f"\n{fixes} thing(s) to fix in src/agents/adapters.py")


if __name__ == "__main__":
    main()
