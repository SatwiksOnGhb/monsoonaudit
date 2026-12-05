"""Loads prompt files. Change a version here when you edit a prompt (frozen at Checkpoint C)."""
from pathlib import Path

VERSIONS = {"investigator": "v3", "judge": "v6", "verifier": "v4", "synthesizer": "v4"}
_DIR = Path(__file__).parent / "prompts"


def load(agent: str, **fmt) -> str:
    text = (_DIR / f"{agent}_{VERSIONS[agent]}.md").read_text(encoding="utf-8")
    return text.format(**fmt) if fmt else text


def version(agent: str) -> str:
    return f"{agent}_{VERSIONS[agent]}"
