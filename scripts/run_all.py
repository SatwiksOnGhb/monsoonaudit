"""The whole flow in one command, step by step, stopping at the first failure.

    python scripts/run_all.py                     # steps: data, build, agents, score, db, dashboard
    python scripts/run_all.py --dry-run           # same, but the agents use a scripted fake LLM (numbers mean nothing; runs go to runs/ka_dry_*)
    python scripts/run_all.py --from score        # start at a step ...
    python scripts/run_all.py --only db           # ... or run one step
    python scripts/run_all.py --list              # show the commands without running them

Steps
  data       check that the data is in place (scripts/get_data.py --check)
  build      Karnataka evidence data from data/raw (scripts/build_karnataka_data.py)
  agents     normal, planted and no-verifier runs on the 29 Karnataka plans (p4_eval.run_karnataka).
             Real run: Ollama must be running with qwen3:14b; about 8-12 h; safe to stop and start again.
  score      planted catch by error type and verifier effect (scoring/p5_karnataka.py)
  db         create the schema and load claims, runs and (if present) the 300-claim evaluation (db/load.py).
             Needs PostgreSQL + PostGIS and the EL_DB_* variables, see db/README.md
  dashboard  streamlit run dashboard/app.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
STEPS = ["data", "build", "agents", "score", "db", "dashboard"]


def commands(step: str, dry: bool) -> list[list[str]]:
    pre = "ka_dry_" if dry else "ka_"
    if step == "data":
        return [[PY, "scripts/get_data.py", "--check"]]
    if step == "build":
        return [[PY, "scripts/build_karnataka_data.py"]]
    if step == "agents":
        return [[PY, "-m", "p4_eval.run_karnataka"] + (["--dry-run"] if dry else [])]
    if step == "score":
        return [[PY, "scoring/p5_karnataka.py", "--normal", f"runs/{pre}normal", "--planted", f"runs/{pre}planted",
                 "--noverifier", f"runs/{pre}noverifier", "--out", "results/karnataka" + ("_dryrun" if dry else "")]]
    if step == "db":
        cmd = [PY, "db/load.py", "--schema", "--p1", "data/p1", "--alias", "data/district_crosswalk.csv",
               "--claims", "data/processed"]
        for n in ("normal", "planted", "noverifier"):
            cmd += ["--run", pre + n, f"runs/{pre}{n}"]
        if (ROOT / "runs/30sep/predictions.csv").exists() and (ROOT / "data/p3_keys").exists():
            cmd += ["--eval", "runs/30sep", "--keys", "data/p3_keys"]
        return [cmd]
    if step == "dashboard":
        return [[PY, "-m", "streamlit", "run", "dashboard/app.py"]]
    raise SystemExit(f"unknown step {step}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from", dest="start", choices=STEPS)
    ap.add_argument("--only", choices=STEPS)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    steps = [a.only] if a.only else STEPS[STEPS.index(a.start):] if a.start else STEPS
    for s in steps:
        for cmd in commands(s, a.dry_run):
            print(f"\n=== {s}: {' '.join(cmd)}", flush=True)
            if a.list:
                continue
            code = subprocess.call(cmd, cwd=ROOT)
            if code:
                print(f"\nstep '{s}' failed (exit {code}); fix it and run: python scripts/run_all.py --from {s}")
                return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
