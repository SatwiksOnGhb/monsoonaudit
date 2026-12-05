"""Cost and time per plan from llm_log.csv.  python -m src.agents.cost outputs/pilot/llm_log.csv"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import yaml


def summary(log: Path, system: str | None = None, cfg: Path = Path("config/llm.yaml")):
    if not log.exists():
        print("no llm_log.csv yet")
        return
    c = yaml.safe_load(cfg.read_text()) if cfg.exists() else {}
    pin, pout = float(c.get("price_in_per_million", 0)), float(c.get("price_out_per_million", 0))
    per = defaultdict(lambda: [0, 0, 0.0, 0])  # in, out, seconds, calls
    agents = defaultdict(int)
    for r in csv.DictReader(log.open()):
        if system and r["system"] != system:
            continue
        d = per[r["census_code_2011"]]
        d[0] += int(r["input_tokens"] or 0)
        d[1] += int(r["output_tokens"] or 0)
        d[2] += float(r["seconds"] or 0)
        d[3] += 1
        agents[r["agent"]] += 1
    if not per:
        print("no LLM calls logged for this system")
        return
    n = len(per)
    tin, tout, secs, calls = (sum(v[i] for v in per.values()) for i in range(4))
    cost = (tin * pin + tout * pout) / 1e6
    print(f"LLM use ({system or 'all systems'}): {n} districts, {calls} calls {dict(agents)}")
    print(f"  per plan: {tin / n:,.0f} in + {tout / n:,.0f} out tokens, {secs / n:,.0f} s, ${cost / n:.4f}")
    print(f"  estimate for 105 plans: ${cost / n * 105:.2f}, {secs / n * 105 / 3600:.1f} h of LLM time")


if __name__ == "__main__":
    summary(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
