"""Run E4, E3, E2 and E1 on the 300 eval claims with the same code and model, then merge.

    python -m p4_eval.run_overnight --onset 30sep    # ONLY after all five have voted yes
    python -m p4_eval.run_overnight --onset 31aug    # if the vote fails
    add --dry-run to test the chain with a scripted LLM (edits no code; its numbers mean nothing)

--onset 30sep changes the two onset search lines and adds one line to decision_rules.md
(backups: *.bak_31aug). After an interruption run the same command again: finished E3/E4
claims are skipped. Outputs go to runs/<onset>/ ; the 11 Nov outputs are not touched.
Takes several hours on the laptop: keep it plugged in and awake, with Ollama running.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .adapters import convert
from .export_agents import export_claims, export_evidence, export_preds

ROOT = Path(__file__).resolve().parents[1]
EVAL = "data/processed/eval/eval_claims_draft.jsonl"
RULES = "contracts/decision_rules.md"
EDITS = {
    "src/agents/standin_tools.py": (
        "    for d in _days(y, 6, 1, 8, 31):\n",
        "    for d in _days(y, 6, 1, 9, 30):  # 1 June to the end of the SW monsoon (30 Sep)\n"),
    "src/p2/preprocessing.py": (
        "    # Search window from June 1 up to end of August\n    search_end = min(total_days - 33, june_1_idx + 92)\n",
        "    # Search window from June 1 to the end of the SW monsoon (30 September)\n"
        "    search_end = min(total_days - 33, june_1_idx + 122)\n"),
}
RULE_LINE = ("Onset search: 1 June to 30 September (end of the SW monsoon). "
             "A year with no such spell by then is left out of the medians.")


def set_onset(root: Path, which: str) -> list[str]:
    """Make the code match `which`. Checks every file before changing any. Returns files changed."""
    plan, state = [], {}
    for rel, (old, new) in EDITS.items():
        raw = (root / rel).read_bytes().decode("utf-8")
        nl = "\r\n" if "\r\n" in raw else "\n"
        old, new = old.replace("\n", nl), new.replace("\n", nl)
        if raw.count(old) == 1:
            state[rel] = "31aug"
        elif raw.count(new) == 1:
            state[rel] = "30sep"
        else:
            raise SystemExit(f"{rel}: onset line not found; nothing changed")
        if which == "30sep" and state[rel] == "31aug":
            plan.append((rel, raw.replace(old, new)))
    if which == "31aug":
        if set(state.values()) != {"31aug"}:
            raise SystemExit("The code already searches to 30 Sep. Restore the *.bak_31aug files first.")
        return []
    rules = (root / RULES).read_bytes().decode("utf-8")
    if RULE_LINE not in rules:
        nl = "\r\n" if "\r\n" in rules else "\n"
        plan.append((RULES, rules.rstrip() + nl + nl + RULE_LINE + nl))
    for rel, text in plan:
        backup = root / (rel + ".bak_31aug")
        if not backup.exists():
            shutil.copy2(root / rel, backup)
        (root / rel).write_bytes(text.encode("utf-8"))
    return [rel for rel, _ in plan]


def keep_awake():
    """Windows only: stop idle sleep while this process runs. Changes no settings."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))  # continuous | system required
        except Exception as e:  # never stop the run for this
            print("could not block sleep:", e)


def check_llm():
    import yaml
    cfg = yaml.safe_load(open(ROOT / "config/llm.yaml", encoding="utf-8"))
    try:
        with urllib.request.urlopen(cfg["base_url"].rstrip("/") + "/models", timeout=15) as r:
            models = [m["id"] for m in json.load(r)["data"]]
    except Exception as e:
        raise SystemExit(f"No LLM at {cfg['base_url']} ({e}). Start Ollama first.")
    if cfg["model"] not in models:
        raise SystemExit(f"Model {cfg['model']} is not installed: ollama pull {cfg['model']}")
    return cfg["model"]


def sh(args, env) -> int:
    print(">", " ".join(str(a) for a in args), flush=True)
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env).returncode


def fake_client():
    reply = '{"label":"INSUFFICIENT","reason":null,"cited_ids":[],"explanation":"dry run"}'
    msg = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: msg)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onset", required=True, choices=["30sep", "31aug"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    keep_awake()
    model = "scripted (dry run)" if a.dry_run else check_llm()
    changed = [] if a.dry_run else set_onset(ROOT, a.onset)  # a dry run never edits code
    print("onset:", a.onset, "| files changed:", changed or "none", "| model:", model)
    out = ROOT / "runs" / (a.onset + ("_dryrun" if a.dry_run else ""))
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "AGENT_TOOLS": "p2", "PYTHONUTF8": "1"}

    bad = []
    for name, extra in (("E4", []), ("E3", ["--no-verifier"])):
        args = ["-m", "src.agents.run", "--eval", EVAL, "--out", out / name, "--resume", *extra]
        if a.dry_run:
            args.append("--fake-llm")
        if sh(args, env) and sh(args, env):  # one automatic retry of the claims that errored
            bad.append(name)
    if bad:
        raise SystemExit(f"{bad} still have errors or stopped. Fix the cause and run the same command again.")

    v4 = out / "E4/eval/verdicts_agents.jsonl"
    v3 = out / "E3/eval/verdicts_agents_noverifier.jsonl"
    export_claims(ROOT / EVAL, out / "eval_claims.csv")
    export_evidence(v4, out / "evidence.jsonl")
    export_preds(v4, "E4_full", out / "preds_E4.csv")
    export_preds(v3, "E3_agents_no_verifier", out / "preds_E3.csv")

    if a.dry_run:
        from .single_llm import run as single
        ev = {d["claim_id"]: d["evidence"] for d in map(json.loads, open(out / "evidence.jsonl", encoding="utf-8"))}
        claims = pd.read_csv(out / "eval_claims.csv", dtype=str)
        single(claims, ev, fake_client(), "fake", (ROOT / RULES).read_text(encoding="utf-8")).to_csv(
            out / "preds_E2.csv", index=False)
    elif sh(["-m", "p4_eval.single_llm", out / "eval_claims.csv", out / "evidence.jsonl", out / "preds_E2.csv"], env):
        raise SystemExit("E2 stopped. Run the same command again.")

    if sh(["p4_eval/rules_only.py", ".", out / "rules_only.csv"], env):
        raise SystemExit("E1 (rules only) failed.")
    convert(out / "rules_only.csv", "E1_rules").to_csv(out / "preds_E1.csv", index=False)

    preds = pd.concat([pd.read_csv(out / f"preds_{s}.csv", dtype={"claim_id": str}) for s in ("E1", "E2", "E3", "E4")], ignore_index=True)
    counts = preds.groupby("system").size()
    if len(counts) != 4 or counts.nunique() != 1:
        raise SystemExit(f"Systems do not cover the same claims: {counts.to_dict()}")
    preds.to_csv(out / "predictions.csv", index=False)
    if sh(["-m", "p4_eval.wrong_numbers", "--out", out / "wrong_numbers.csv", "--verdicts", f"E4_full={v4}",
           "--verdicts", f"E3_agents_no_verifier={v3}", "--e2", out / "preds_E2.csv",
           "--evidence", out / "evidence.jsonl"], env):
        raise SystemExit("wrong-number count failed (predictions.csv is already written).")
    (out / "run_info.json").write_text(json.dumps({"onset": a.onset, "model": model, "dry_run": a.dry_run,
                                                   "claims_per_system": int(counts.iloc[0])}, indent=2))
    print(pd.crosstab(preds["system"], preds["label"]).to_string())
    print("done ->", out / "predictions.csv")


if __name__ == "__main__":
    main()
