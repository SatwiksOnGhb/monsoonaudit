"""Phase 3 runs on P1's 60 labelled Karnataka claims (86 checks, 24 districts). One command, resume-safe.

    python -m p4_eval.run_phase3              # real run: Ollama with qwen3:14b must be running (about 4-5 h)
    python -m p4_eval.run_phase3 --dry-run    # scripted LLM into runs/phase3_dry (numbers mean nothing)
    python -m p4_eval.run_phase3 --list       # show the steps
    python -m p4_eval.run_phase3 --only B_t0  # one step (or several names)

Versions (same claims, same data, same model qwen3:14b):
  A  AI alone: one prompt with the evidence                       (p4_eval.single_llm)
  B  AI + grounding check: agents + Verifier, code rules OFF       (src.agents.run --no-rule-check)
  C  AI + grounding + rules: the full system                       (src.agents.run)
  D  rules alone: no AI, already scored from runs/ka_normal (needs no repeats)
t0 = temperature 0 (the frozen setting, one answer). 1-3 = three repeat tries at temperature 0.7: the share of tries
that agree with the t0 answer is the confidence score. C_t0 is the existing normal Karnataka run.
Order = importance: B_t0 first (answers the research question), then A, then B tries, then C tries.
If it stops (sleep, crash), run the same command again: finished steps are skipped and the rest resume.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TRY_T = 0.7
STEPS = ([("B_t0", "agents", 0.0, ["--no-rule-check"]), ("A_t0", "single", 0.0, [])]
         + [(f"A_{i}", "single", TRY_T, []) for i in (1, 2, 3)]
         + [(f"B_{i}", "agents", TRY_T, ["--no-rule-check"]) for i in (1, 2, 3)]
         + [(f"C_{i}", "agents", TRY_T, []) for i in (1, 2, 3)])
EST_MIN = {"B_t0": 40, "A_t0": 10, "A_1": 10, "A_2": 10, "A_3": 10, "B_1": 40, "B_2": 40, "B_3": 40,
           "C_1": 30, "C_2": 30, "C_3": 30}


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def agent_status(out: Path, expected: int) -> tuple[int, int]:
    v = [r for f in sorted((out / "karnataka").glob("*/verdicts_agents*.jsonl")) for r in rows(f)]
    return len(v), sum(r.get("verifier") == "error" for r in v)


def run_agent(name, temp, extra, out, inp, env, dry) -> int:
    codes = json.loads((inp / "districts.json").read_text())
    args = [sys.executable, "-m", "p4_eval.phase3_agent", "--stage", "karnataka", "--out", str(out), "--resume",
            "--districts", *map(str, codes), *extra] + (["--fake-llm"] if dry else [])
    env = {**env, "PHASE3_TEMP": str(temp), "PHASE3_IDS": str(inp / "claim_ids.json")}
    print(">", name, "temperature", temp, " ".join(extra), flush=True)
    return subprocess.run(args, cwd=ROOT, env=env).returncode


def run_single(name, temp, out, inp, dry):
    import pandas as pd
    import yaml

    from p4_eval import single_llm
    out.mkdir(parents=True, exist_ok=True)
    claims = pd.read_csv(inp / "claims_ka60.csv", dtype=str)
    ev = {d["claim_id"]: d["evidence"] for d in map(json.loads, open(inp / "evidence_ka60.jsonl", encoding="utf-8"))}
    rules = (ROOT / "contracts/decision_rules.md").read_text(encoding="utf-8")
    cfg = yaml.safe_load(open(ROOT / "config/llm.yaml", encoding="utf-8"))
    if dry:
        from p4_eval.run_overnight import fake_client
        client, extra, no_think = fake_client(), {}, False
    else:
        from openai import OpenAI
        client = OpenAI(base_url=cfg["base_url"], api_key="none", timeout=cfg.get("timeout", 120),
                        max_retries=cfg.get("max_retries", 4))
        no_think = bool(cfg.get("no_think", False))
        extra = {"max_tokens": cfg.get("max_tokens", 1500)}
        if no_think:
            extra["reasoning_effort"] = "none"
    print(">", name, "temperature", temp, "single prompt, 60 claims", flush=True)
    df = single_llm.run(claims, ev, client, cfg["model"], rules, run_id=name, temperature=temp,
                        extra=extra, no_think=no_think)
    df.to_csv(out / "preds.csv", index=False)
    print(df["label"].value_counts().to_string(), "| parse errors:", int(df["parse_error"].sum()), flush=True)
    return int(df["parse_error"].sum()), len(df)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*", help="step names, e.g. B_t0 A_1")
    a = ap.parse_args(argv)
    if a.list:
        for n, kind, t, ex in STEPS:
            print(f"{n:<5} {kind:<7} temp {t:<4} {' '.join(ex):<16} ~{EST_MIN[n]} min")
        print("total about", sum(EST_MIN.values()) / 60, "h")
        return 0
    os.chdir(ROOT)
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ["PYTHONUNBUFFERED"] = "1"
    from p4_eval.run_karnataka import check_llm, keep_awake
    keep_awake()
    model = "scripted (dry run)" if a.dry_run else check_llm()
    base = ROOT / "runs" / ("phase3_dry" if a.dry_run else "phase3")
    inp = ROOT / "runs/phase3/inputs"
    if not (inp / "meta.json").exists():
        from p4_eval import phase3_prepare
        phase3_prepare.main([])
    meta = json.loads((inp / "meta.json").read_text())
    env = {**os.environ, "AGENT_TOOLS": "p2", "AGENT_P2_DATA": "data/p2_karnataka"}
    base.mkdir(parents=True, exist_ok=True)
    from src.agents.run import resolve_rules, run_versions
    rules, _ = resolve_rules(None, a.dry_run)
    (base / "PHASE3_SETUP.txt").write_text(
        f"Phase 3 setup {time.strftime('%Y-%m-%d %H:%M')}\nmodel: {model}\nclaims: {meta['claims']} "
        f"({meta['checks']} checks, {meta['districts']} districts)\nrepeat tries: temperature {TRY_T}; t0 = temperature 0\n"
        f"versions with rule check: {run_versions(rules, True)}\nversions without (B): {run_versions(rules, False)}\n",
        encoding="utf-8")
    status, t_all = {}, time.time()
    for name, kind, temp, extra in STEPS:
        if a.only and name not in a.only:
            continue
        out = base / name
        done = out / "DONE.json"
        if done.exists():
            print(f"[{name}] already done, skipping", flush=True)
            status[name] = json.loads(done.read_text())
            continue
        t0 = time.time()
        if kind == "agents":
            if run_agent(name, temp, extra, out, inp, env, a.dry_run):  # one retry of anything that errored
                run_agent(name, temp, extra, out, inp, env, a.dry_run)
            n, errs = agent_status(out, meta["checks"])
            ok = n >= meta["checks"] and errs / max(n, 1) < 0.05
        else:
            errs, n = run_single(name, temp, out, inp, a.dry_run)
            ok = errs / max(n, 1) < 0.05 and n == meta["claims"]
        res = {"step": name, "temperature": temp, "verdicts": n, "errors": errs, "ok": ok,
               "minutes": round((time.time() - t0) / 60, 1)}
        status[name] = res
        if ok:
            done.write_text(json.dumps(res), encoding="utf-8")
        print("STEP", json.dumps(res), flush=True)
        (base / "STATUS.txt").write_text("\n".join(json.dumps(v) for v in status.values()) + "\n", encoding="utf-8")
    print("ALL DONE", f"{(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 0 if all(v.get("ok") for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
