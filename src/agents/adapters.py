"""THE ONLY FILE THAT KNOWS TEAMMATES' NAMES.

On merge day: run `python -m src.agents.check_merge`, then fix the lines it reports HERE.
Nothing else in src/agents/ should need to change.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

from . import contracts as C

# ---------------- Labels (agree with Person 5) ----------------
# internal label -> label written to verdict files
LABEL_MAP = {C.SUPPORTED: "supported", C.CONTRADICTED: "contradicted", C.NEE: "not_enough_evidence"}

# ---------------- Tools (agree with Person 2) ----------------
REGISTRY_MODULE = "src.tools.registry"   # their module
REGISTRY_FUNC = "call"                   # their function: call(name, args) -> dict
TOOL_MAP: dict[str, str] = {}            # my tool name -> their tool name, only if different
ARG_MAP = {"code": "code"}               # my arg name -> their arg name, e.g. {"code": "census_code_2011"}
PERIOD_AS = "list"                       # how old/recent are passed: "list" [1981, 2010] or "str" "1981-2010"

# ---------------- Data access (Person 1) ----------------
ACCESS_MODULE = "src.data.access"
LIST_DISTRICTS_FUNC = "list_districts"   # list_districts(stage) -> list[int]

# ---------------- Paths (Persons 3 and 5) ----------------
PATHS = {
    "claims": "data/processed/claims",
    "claims_planted": "data/processed/claims_planted",
    "stages": "config/stages.yaml",
    "outputs": "outputs",
    "rules": "contracts/decision_rules.md",
}

MOCK_DISTRICTS = [9001, 9002]


def tools_backend() -> str:
    """AGENT_TOOLS=mock|standin|p2|real. Default: mock if DATA_BACKEND=mock, else real if the registry imports."""
    choice = os.environ.get("AGENT_TOOLS", "auto")
    if choice != "auto":
        return choice
    if os.environ.get("DATA_BACKEND", "mock") == "mock":
        return "mock"
    try:
        importlib.import_module(REGISTRY_MODULE)
        return "real"
    except ImportError:
        return "mock"


def _to_their_args(args: dict) -> dict:
    out = {}
    for k, v in args.items():
        if k in ("old", "recent") and PERIOD_AS == "str" and isinstance(v, (list, tuple)):
            v = f"{v[0]}-{v[1]}"
        out[ARG_MAP.get(k, k)] = v
    return out


def call_tool(name: str, args: dict) -> dict:
    """Run one tool by MY name with MY arg names. Returns a dict in contract format."""
    backend = tools_backend()
    if backend == "mock":
        from . import mock_tools
        return mock_tools.call(name, args)
    if backend == "standin":  # temporary: Person 1's pilot CSVs, until Person 2's registry exists
        from . import standin_tools
        return standin_tools.call(name, args)
    if backend == "p2":  # 11 tools on Person 2's data pipeline (IMD 1981-2025, P2 crop names)
        from . import standin_tools
        return standin_tools.call(name, args, data_dir=os.environ.get("AGENT_P2_DATA", "data/p2_pilot"),
                                  source="P2 pipeline: IMD 1981-2025 (P2 grid method) + crop data, P2 crop names")
    fn = getattr(importlib.import_module(REGISTRY_MODULE), REGISTRY_FUNC)
    out = fn(TOOL_MAP.get(name, name), _to_their_args(args))
    if not isinstance(out, dict):
        out = {"value": out}
    return out


def list_districts(stage: str) -> list[int]:
    if stage == "mock":
        return MOCK_DISTRICTS
    try:
        fn = getattr(importlib.import_module(ACCESS_MODULE), LIST_DISTRICTS_FUNC)
        return [int(c) for c in fn(stage)]
    except (ImportError, AttributeError):
        import yaml
        p = Path(PATHS["stages"])
        if not p.exists():
            raise SystemExit(f"No {ACCESS_MODULE}.{LIST_DISTRICTS_FUNC} and no {p}; pass --districts")
        data = yaml.safe_load(p.read_text()) or {}
        stage_val = data.get(stage, data.get("stages", {}).get(stage))
        if isinstance(stage_val, dict):
            stage_val = stage_val.get("districts", [])
        return [int(c) for c in stage_val or []]


def out_label(internal: str) -> str:
    return LABEL_MAP[internal]


def in_label(team_label: str) -> str:
    rev = {v: k for k, v in LABEL_MAP.items()}
    return rev.get(team_label, team_label)


# ---------------- Person 3's claim format -> the contract's ----------------
# Person 3 exports their stored claims (p3/claims/schema.py) plus rule_type / rule_crops / rule_note.
# Claims with no rule_type are skipped; a crop change naming several crops becomes one claim per crop
# (the contract's "one claim per situation and crop"), keeping source_claim_id so scores can map back.
import calendar as _cal


def _p3_date(month, week, end=False) -> str | None:
    """Week-of-month (1-4, as in Person 3's dates.py) -> DD-MM. Week 4 runs to the month's end."""
    if not month or not week:
        return None
    m, w = int(month), int(week)
    if end:
        day = _cal.monthrange(2001, m)[1] if w >= 4 else 7 * w
    else:
        day = 7 * (w - 1) + 1
    return f"{day:02d}-{m:02d}"


def _p3_season(s) -> str:
    return {"kharif": "Kharif", "rabi": "Rabi", "summer": "Summer", "whole_year": "Whole Year"}.get(
        str(s or "").lower(), "Total")


def is_p3_claim(row: dict) -> bool:
    return "statement" in row and "rule_type" in row


def from_p3(row: dict) -> list[dict]:
    """One Person 3 record -> zero or more contract claims."""
    t = row.get("rule_type")
    if not t or row.get("check_status") == "not_checkable":
        return []
    base = {"claim_id": str(row["claim_id"]), "census_code_2011": int(row["census_code_2011"]),
            "claim_type": t, "text": row.get("statement", ""), "page": row.get("page"),
            "source_quote": " … ".join(row.get("quote_parts") or []), "source_claim_id": str(row["claim_id"]),
            "plan_id": row.get("plan_id"), "rule_note": row.get("rule_note"),
            "check_status": row.get("check_status"), "eval_id": row.get("eval_id")}
    crops = row.get("rule_crops") or []
    if t == "rainfall_normal":
        period = {"sw_monsoon": "monsoon", "annual": "annual"}.get(row.get("season"), row.get("season"))
        return [{**base, "params": {"period": period, "metric": row.get("metric"), "value": row.get("value")}}]
    if t == "onset_normal":
        return [{**base, "params": {"onset_month": row.get("start_month"), "onset_week_of_month": row.get("start_week")}}]
    if t == "normal_crop":
        if not crops:
            return []
        return [{**base, "params": {"crop": crops[0], "plan_crop": row.get("crop"), "season": _p3_season(row.get("season")),
                                    "water_regime": row.get("water_regime"), "value_000ha": row.get("value")}}]
    if t == "sowing_window":
        s = _p3_date(row.get("start_month"), row.get("start_week"))
        e = _p3_date(row.get("end_month") or row.get("start_month"), row.get("end_week") or row.get("start_week"), end=True)
        if not s or not e:
            return []
        return [{**base, "params": {"crop": row.get("crop"), "season": _p3_season(row.get("season")),
                                    "start_date": s, "end_date": e}}]
    if t == "recommended_action":
        dw = row.get("delay_weeks")
        situation = f"delay_{dw}w" if dw else (row.get("condition") or "")
        out = []
        for c in crops:
            out.append({**base, "claim_id": f"{row['claim_id']}~{c}",
                        "params": {"situation": situation, "recommended_crop": c,
                                   "replaces_crop": row.get("normal_crop")}})
        return out
    return []


def convert_claims(rows: list[dict]) -> list[dict]:
    """Pass contract claims through; convert Person 3 records."""
    out = []
    for r in rows:
        out += from_p3(r) if is_p3_claim(r) else [r]
    return out
