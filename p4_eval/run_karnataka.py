"""Karnataka district runs (29 plans): normal, planted, no-verifier. One command, resume-safe.

    python -m p4_eval.run_karnataka             # real run: Ollama must be running with qwen3:14b
    python -m p4_eval.run_karnataka --dry-run   # scripted LLM into runs/ka_dryrun (numbers mean nothing)

Order: normal (766 LLM checks, ~7 h) -> planted (copies the normal verdict for every claim the plant
did not touch, so only ~158 fresh checks, ~1.5 h) -> no verifier (~4 h).
If it stops, run the same command again: finished claims are skipped.

Writes: FROZEN.txt (prompt versions + rules hash + code hashes), runs/<run>/CHECK.txt per run (step 4),
runs/ka_normal/COST_PER_PLAN.txt (step 9). Nothing else in the project is edited.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = "data/p2_karnataka"
STAGE = "karnataka"
RULES = ROOT / "contracts/decision_rules.md"


def keep_awake():
    """Windows only: stop idle sleep while this process runs. Changes no settings."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))
        except Exception as e:
            print("could not block sleep:", e)


def check_llm() -> str:
    import yaml
    cfg = yaml.safe_load(open(ROOT / "config/llm.yaml", encoding="utf-8"))
    try:
        with urllib.request.urlopen(cfg["base_url"].rstrip("/") + "/models", timeout=15) as r:
            models = [m["id"] for m in json.load(r)["data"]]
    except Exception as e:
        raise SystemExit(f"No LLM at {cfg['base_url']} ({e}). Start Ollama first.")
    if cfg["model"] != "qwen3:14b":
        raise SystemExit(f"config/llm.yaml model is {cfg['model']}; the final runs use qwen3:14b.")
    if cfg["model"] not in models:
        raise SystemExit(f"Model {cfg['model']} is not installed: ollama pull {cfg['model']}")
    return cfg["model"]


def sha(p: Path, n=12) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:n]


def write_frozen(model: str, dry: bool):
    """Step 8: the prompt freeze. Prompt versions, rules hash, rule-check version, code and data hashes."""
    sys.path.insert(0, str(ROOT))
    from src.agents import prompts
    from src.agents.run import resolve_rules, run_versions
    rules, _ = resolve_rules(None, dry)
    v = run_versions(rules, rule_check=True)
    lines = [f"FROZEN {time.strftime('%Y-%m-%d %H:%M')} (Karnataka district runs)",
             f"model: {model}", "", "prompt versions + rules hash (stamped on every verdict):"]
    lines += [f"  {k}: {x}" for k, x in v.items()]
    lines += ["", "files (sha256, first 12):"]
    files = sorted((ROOT / "src/agents").glob("*.py")) + sorted((ROOT / "src/agents/prompts").glob("*"))
    files += [RULES, ROOT / "config/llm.yaml", ROOT / "config/stages.yaml", ROOT / DATA / "daily_rainfall.csv",
              ROOT / DATA / "crop_records.csv"]
    for f in files:
        if f.is_file():
            lines.append(f"  {f.relative_to(ROOT).as_posix()}: {sha(f)}")
    lines += ["", "Changes after the 300-claim run (5 Dec 2026):",
              "  - top_crops ties are ordered by crop name (Ginger / Dry Ginger flipped rank 10/11 between processes)",
              "  - run.py --reuse-from: the planted run copies the normal verdict for claims the plant left unchanged"]
    text = "\n".join(lines) + "\n"
    out = ROOT / ("FROZEN_dryrun.txt" if dry else "FROZEN.txt")
    if out.exists():
        old = out.read_text(encoding="utf-8").split("\n", 1)[1]
        if old == text.split("\n", 1)[1]:
            return out
        out.replace(out.with_name(out.name + time.strftime(".old_%Y%m%d_%H%M")))
    out.write_text(text, encoding="utf-8")
    return out


def sh(args, env) -> int:
    print(">", " ".join(str(a) for a in args), flush=True)
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env).returncode


def check_run(out: Path, system: str, expect_model: str | None) -> dict:
    """Step 4: failures under 5% and the model name in the log."""
    ver, errs = 0, 0
    for f in sorted((out / STAGE).glob(f"*/verdicts_{system}.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                v = json.loads(line)
                ver += 1
                errs += v.get("verifier") == "error"
    models = set()
    log = out / STAGE / "llm_log.csv"
    if log.exists():
        models = {r["model"] for r in csv.DictReader(log.open(encoding="utf-8"))}
    fails = (out / STAGE / "failures.csv")
    n_fail = max(sum(1 for _ in fails.open(encoding="utf-8")) - 1, 0) if fails.exists() else 0
    rate = 100 * errs / max(ver, 1)
    ok = rate < 5 and (expect_model is None or models == {expect_model})
    text = (f"{out.name} ({system}): {ver} verdicts, {errs} errors ({rate:.1f}%), district failures logged: {n_fail}\n"
            f"models in llm_log.csv: {sorted(models)}\n"
            f"CHECK: {'PASS' if ok else 'FAIL'} (errors under 5% and model = {expect_model})\n")
    (out / "CHECK.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return {"ok": ok, "verdicts": ver, "errors": errs}


def cost_report(out: Path, system: str):
    """Step 9: time and cost per plan."""
    import io
    from contextlib import redirect_stdout
    sys.path.insert(0, str(ROOT))
    from src.agents.cost import summary
    buf = io.StringIO()
    with redirect_stdout(buf):
        summary(out / STAGE / "llm_log.csv", system=system)
    res = out / STAGE / "district_results.jsonl"
    rows = [json.loads(l) for l in res.read_text(encoding="utf-8").splitlines() if l.strip()] if res.exists() else []
    secs = sorted((r["seconds"], r["census_code_2011"]) for r in rows)
    extra = ""
    if secs:
        extra = (f"wall time per plan (incl. reused checks): mean {sum(s for s, _ in secs) / len(secs):.0f} s, "
                 f"min {secs[0][0]:.0f} s (district {secs[0][1]}), max {secs[-1][0]:.0f} s (district {secs[-1][1]}); "
                 f"total {sum(s for s, _ in secs) / 3600:.2f} h for {len(secs)} plans\n")
    (out / "COST_PER_PLAN.txt").write_text(buf.getvalue() + extra + "price: $0 (local Ollama)\n", encoding="utf-8")
    print(buf.getvalue() + extra, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["normal", "planted", "noverifier"], help="run one stage only")
    a = ap.parse_args(argv)
    keep_awake()
    model = "scripted (dry run)" if a.dry_run else check_llm()
    frozen = write_frozen(model, a.dry_run)
    print("prompt freeze:", frozen.name, "| model:", model, flush=True)
    pre = "ka_dry_" if a.dry_run else "ka_"
    runs = ROOT / "runs"
    env = {**os.environ, "AGENT_TOOLS": "p2", "AGENT_P2_DATA": DATA, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    stages = [("normal", "agents", []),
              ("planted", "agents_planted", ["--planted", "--reuse-from", str(runs / (pre + "normal") / STAGE)]),
              ("noverifier", "agents_noverifier", ["--no-verifier"])]
    results = {}
    for name, system, extra in stages:
        if a.only and a.only != name:
            continue
        out = runs / (pre + name)
        args = ["-m", "src.agents.run", "--stage", STAGE, "--out", out, "--resume", *extra]
        if a.dry_run:
            args.append("--fake-llm")
        t0 = time.time()
        if sh(args, env) and sh(args, env):  # one automatic retry of anything that errored
            print(f"[{name}] still has failures after a retry; see {out / STAGE / 'failures.csv'}", flush=True)
        r = check_run(out, system, None if a.dry_run else model)
        r["hours"] = round((time.time() - t0) / 3600, 2)
        results[name] = r
        if name == "normal":
            cost_report(out, system)
            if not r["ok"] and not a.dry_run:
                raise SystemExit("Normal run failed the check (errors 5% or more, or wrong model). "
                                 "Fix the cause and run the same command again; later runs are not started.")
    (runs / (pre + "summary.json")).write_text(json.dumps({"model": model, "stages": results}, indent=2))
    print("ALL DONE", json.dumps(results), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
