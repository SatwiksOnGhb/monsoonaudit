"""One Phase 3 agent run (called by run_phase3.py). Wraps src.agents.run without editing src/:
  - only the Phase 3 claims (PHASE3_IDS = claim_ids.json)
  - sampling temperature PHASE3_TEMP (0 = the frozen setting; 0.7 for repeat tries)
  - no district drafts (the Synthesizer's LLM calls are not needed for scoring)
All other arguments go to src.agents.run (e.g. --no-rule-check, --fake-llm, --resume, --districts).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from src.agents import run as R  # noqa: E402
from src.agents.synthesizer import score  # noqa: E402

IDS = set(json.loads(Path(os.environ["PHASE3_IDS"]).read_text(encoding="utf-8")))
TEMP = float(os.environ.get("PHASE3_TEMP", "0"))
_current, _load = R.current_claims, R.load_llm


def current_claims(code, args):
    return [c for c in _current(code, args) if c["claim_id"].split("~")[0] in IDS]


def load_llm():
    llm = _load()
    llm.temperature = TEMP
    return llm


R.current_claims = current_claims
R.load_llm = load_llm
R.synthesize = lambda claims, verdicts, llm, stage, system, code: {
    "census_code_2011": code, "stage": stage, "system": system, **score(verdicts), "draft_updates": []}

if __name__ == "__main__":
    sys.exit(R.main())
