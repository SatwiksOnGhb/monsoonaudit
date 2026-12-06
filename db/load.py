"""Load the MonsoonAudit database.

    python db/load.py --schema                      # create tables, views, functions (db/schema/*.sql)
    python db/load.py --p1 data/p1                  # Person 1's CSVs: districts (+geometry), rainfall, temperature, crops, ...
    python db/load.py --alias data/district_crosswalk.csv
    python db/load.py --claims data/claims          # claims/ + claims_planted/ (+ planted errors by comparing the two)
    python db/load.py --run ka_normal runs/ka_normal                 # Karnataka run folders (also: ka_planted, ka_noverifier)
    python db/load.py --eval runs/30sep --keys data/p3_keys          # 300-claim evaluation + answer keys
    python db/load.py --dry-run --claims ... --run ...               # parse only, no database, print row counts

Several steps can be given in one call; they run in the order above. Re-running a --run or --eval step replaces
that run's rows. Connection: EL_DB_HOST, EL_DB_PORT, EL_DB_NAME (default EL), EL_DB_USER, EL_DB_PASSWORD, EL_DB_SSLMODE (set to require for a hosted database)
(or the usual PG* variables / .pgpass). No password is stored in this repo.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from pathlib import Path

SCHEMA_DIR = Path(__file__).parent / "schema"
LABELS = {"SUPPORTED": "supported", "CONTRADICTED": "contradicted", "INSUFFICIENT": "not_enough_evidence",
          "supported": "supported", "contradicted": "contradicted", "not_enough_evidence": "not_enough_evidence"}
TYPE_OF = {"rainfall_normal": "rainfall figure", "monsoon_onset": "onset week", "sowing_window": "sowing window",
           "crop_area": "crop (not grown)", "contingency_crop_change": "crop (not grown)"}
IGNORE_IN_DIFF = {"statement", "quote_parts", "quote_match"}
KEYS = {"real200": "final_labels_real.csv", "gold56": "answer_key_real_gold56.csv", "agreed22": "answer_key_real_agreed.csv",
        "P1_128": "answer_key_real_P1.csv", "P2_128": "answer_key_real_P2.csv", "planted_100": "answer_key_planted_100.csv",
        "key_300": "answer_key_300.csv"}


# ----------------------------------------------------------------------------- helpers
def norm(s) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower())


def to_int(x):
    try:
        return None if x in (None, "", "None", "nan") else int(float(x))
    except (TypeError, ValueError):
        return None


def to_num(x):
    try:
        return None if x in (None, "", "None", "nan") else float(x)
    except (TypeError, ValueError):
        return None


def read_jsonl(p: Path) -> list[dict]:
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def connect():
    import psycopg2

    kw = {k: v for k, v in {"host": os.environ.get("EL_DB_HOST"), "port": os.environ.get("EL_DB_PORT"),
                            "dbname": os.environ.get("EL_DB_NAME", "EL"), "user": os.environ.get("EL_DB_USER"),
                            "password": os.environ.get("EL_DB_PASSWORD"), "sslmode": os.environ.get("EL_DB_SSLMODE")}.items() if v}
    return psycopg2.connect(**kw)


# ----------------------------------------------------------------------------- parsing (no database)
def build_alias(crosswalk: Path, district_names) -> list[dict]:
    """One row per crosswalk row; district_name = the P1 district it matches by name (None if none)."""
    by_norm = {norm(n): n for n in district_names}
    rows = []
    for r in read_csv(crosswalk):
        cands = [r.get("crop_district"), r.get("map_district_2011")] + [p for p in (r.get("plan_district") or "").split(";")]
        name = next((by_norm[norm(c)] for c in cands if c and norm(c) in by_norm), None)
        rows.append({"state": r["state"], "census_code_2011": int(r["census_code_2011"]), "district_name": name,
                     "plan_district": r.get("plan_district") or None, "crop_district": r.get("crop_district") or None,
                     "crop_district_code": to_int(r.get("crop_district_code")), "map_district_2011": r.get("map_district_2011") or None,
                     "relation": r.get("relation") or None, "series_group": r.get("series_group") or None, "note": r.get("note") or None})
    return rows


def canonical_names(alias_rows) -> dict[int, str]:
    """census code -> one district name (same logic as the view v_district_code)."""
    best: dict[int, tuple] = {}
    for a in alias_rows:
        if not a["district_name"]:
            continue
        plan = (a["plan_district"] or "").lower()
        key = (not (a["relation"] in ("same", "renamed")),
               not (plan == a["district_name"].replace("_", " ").lower()), a["district_name"])
        c = a["census_code_2011"]
        if c not in best or key < best[c][0]:
            best[c] = (key, a["district_name"])
    return {c: v[1] for c, v in best.items()}


def claim_row(c: dict, version: str, names: dict[int, str]) -> tuple:
    code = int(c["census_code_2011"])
    return (c["claim_id"], version, code, c["plan_id"], c.get("state") or c["plan_id"].split("/")[0],
            names.get(code), c["claim_type"], c.get("rule_type"), c["statement"], c.get("season"), c.get("crop"),
            c.get("metric"), to_num(c.get("value")), to_int(c.get("page")), c.get("check_status"), json.dumps(c))


def parse_claims(claims_dir: Path, names: dict[int, str], states=None):
    """(claim rows for real + planted, planted-by-diff rows)."""
    claims_dir = Path(claims_dir)
    real_dir, planted_dir = claims_dir / "claims", claims_dir / "claims_planted"
    if not real_dir.exists():  # the folder given is claims/ itself
        real_dir, planted_dir = claims_dir, claims_dir.parent / "claims_planted"
    rows, planted = [], []
    for f in sorted(real_dir.glob("*.jsonl")):
        real = {c["claim_id"]: c for c in read_jsonl(f)}
        if states and not any(c.get("state") in states for c in real.values()):
            continue
        rows += [claim_row(c, "real", names) for c in real.values()]
        for p in read_jsonl(planted_dir / f.name):
            rows.append(claim_row(p, "planted", names))
            r = real.get(p["claim_id"])
            if r and (any(r.get(k) != p.get(k) for k in r if k not in IGNORE_IN_DIFF) or r["statement"] != p["statement"]):
                planted.append((p["claim_id"], "planted", int(p["census_code_2011"]), TYPE_OF.get(p["claim_type"], p["claim_type"]),
                                "contradicted", None, "diff", r["statement"], p["statement"]))
    return rows, planted


def parse_run(root: Path, system: str, planted: bool):
    """Verdicts, evidence, district results, drafts and LLM calls of one Karnataka run folder."""
    root = Path(root)
    vfile = "verdicts_" + system + ".jsonl"
    verdicts, results, calls = [], [], []
    for d in sorted((root / "karnataka").glob("*")):
        if d.is_dir():
            verdicts += [v for v in read_jsonl(d / vfile) if v.get("verifier") != "error"]
    results = read_jsonl(root / "karnataka" / "district_results.jsonl")
    log = root / "karnataka" / "llm_log.csv"
    calls = read_csv(log) if log.exists() else []
    return verdicts, results, calls


def code_final(v: dict) -> str:
    """Label with the code rule check as the last word on 'disputed' verdicts."""
    rc = v.get("rule_checks") or []
    if v.get("verifier") == "disputed" and rc and rc[-1].get("rules"):
        return rc[-1]["rules"]
    return v["label"]


def verdict_row(run_id, v: dict, version: str) -> tuple:
    from psycopg2.extras import Json  # noqa: WPS433 (only needed when loading)

    base, _, crop = v["claim_id"].partition("~")
    return (run_id, base, crop, version, to_int(v.get("census_code_2011")), v.get("eval_id"), v["label"], code_final(v),
            v.get("reason"), v.get("explanation"), v.get("verifier"), v.get("check_status"), to_int(v.get("rounds")),
            to_num(v.get("seconds")), v.get("reused_from"), Json(v.get("cited_call_ids")), Json(v.get("judge_errors")),
            Json(v.get("rule_checks")), Json(v.get("prompt_versions")))


def eval_code_final(verdict_file: Path) -> dict[str, str]:
    """eval_id -> E4 label with the code rule check final (a claim with several crop variants: contradicted > supported)."""
    groups: dict[str, list[str]] = {}
    for v in read_jsonl(verdict_file):
        groups.setdefault(v["eval_id"], []).append(code_final(v))
    out = {}
    for e, labs in groups.items():
        out[e] = "contradicted" if "contradicted" in labs else ("supported" if all(x == "supported" for x in labs) else "not_enough_evidence")
    return out


# ----------------------------------------------------------------------------- loading
def run_sql_files(cur):
    for f in sorted(SCHEMA_DIR.glob("*.sql")):
        cur.execute(f.read_text(encoding="utf-8"))
        print("schema:", f.name)


def copy_csv(cur, table: str, csv_path: Path, columns: list[str]):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        cur.copy_expert(f"COPY {table} ({', '.join(columns)}) FROM STDIN WITH (FORMAT csv, HEADER true)", f)


def load_p1(cur, d: Path):
    from psycopg2.extras import execute_values

    cur.execute("SELECT count(*) FROM districts")
    if cur.fetchone()[0]:
        print("p1: districts already loaded, skipping (truncate the tables to reload)")
        return
    rows = [(int(r["district_id"]), r["district_name"], r["geometry"]) for r in read_csv(d / "districts.csv")]
    execute_values(cur, "INSERT INTO districts (district_id, district_name, geom) VALUES %s",
                   [(i, n, g) for i, n, g in rows],
                   template="(%s, %s, ST_Multi(ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326)))")
    print("p1: districts", len(rows))
    spec = {"crop_records": ["record_id", "crop_year", "state_name", "state_code", "district_name", "district_code", "crop_name",
                             "crop_code", "crop_type", "season", "area", "area_unit", "production", "production_unit",
                             "crop_yield", "yield_unit"],
            "daily_rainfall": ["district_name", "log_date", "rainfall_mm"],
            "daily_temperature": ["district_name", "log_date", "tmax_c", "tmin_c", "tmax_coverage_pct", "tmin_coverage_pct"],
            "annual_climate_indicators": None, "rainfall_xagg_grid_cells": ["mapping_id", "district_name", "pixel_index",
                                                                            "latitude", "longitude", "relative_area"]}
    for table, cols in spec.items():
        if cols is None:  # all columns, in file order
            cols = list(read_csv_header(d / f"{table}.csv"))
        copy_csv(cur, table, d / f"{table}.csv", cols)
        cur.execute(f"SELECT count(*) FROM {table}")
        print("p1:", table, cur.fetchone()[0])
    cur.execute("REFRESH MATERIALIZED VIEW mv_jjas_rainfall")


def read_csv_header(p: Path) -> list[str]:
    with open(p, encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def load_alias(cur, crosswalk: Path):
    from psycopg2.extras import execute_values

    cur.execute("SELECT district_name FROM districts")
    rows = build_alias(crosswalk, [r[0] for r in cur.fetchall()])
    cur.execute("TRUNCATE district_alias RESTART IDENTITY")
    cols = ["state", "census_code_2011", "district_name", "plan_district", "crop_district", "crop_district_code",
            "map_district_2011", "relation", "series_group", "note"]
    execute_values(cur, f"INSERT INTO district_alias ({', '.join(cols)}) VALUES %s", [tuple(r[c] for c in cols) for r in rows])
    print("alias:", len(rows), "rows,", sum(r["district_name"] is None for r in rows), "without a district geometry")


def names_from_db(cur) -> dict[int, str]:
    cur.execute("SELECT census_code_2011, district_name FROM v_district_code")
    return dict(cur.fetchall())


def load_claims(cur, claims_dir: Path, states=None):
    from psycopg2.extras import execute_values

    rows, planted = parse_claims(claims_dir, names_from_db(cur), states)
    cols = "claim_id, claim_version, census_code_2011, plan_id, state, district_name, claim_type, rule_type, statement, " \
           "season, crop, metric, value, page, check_status, raw"
    cur.execute("DELETE FROM planted_error")
    cur.execute("DELETE FROM claim")
    execute_values(cur, f"INSERT INTO claim ({cols}) VALUES %s", rows, page_size=1000)
    execute_values(cur, "INSERT INTO planted_error (claim_id, claim_version, census_code_2011, error_type, expected_label, "
                        "expected_reason, source, plan_statement, planted_statement) VALUES %s ON CONFLICT DO NOTHING", planted)
    print("claims:", len(rows), "| planted errors found by comparing real and planted claims:", len(planted))


def replace_run(cur, name: str, **fields) -> int:
    from psycopg2.extras import Json

    cur.execute("DELETE FROM run WHERE name = %s", (name,))
    cols = ["name"] + list(fields)
    vals = [name] + [Json(v) if isinstance(v, (dict, list)) else v for v in fields.values()]
    cur.execute(f"INSERT INTO run ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) RETURNING run_id", vals)
    return cur.fetchone()[0]


def load_run(cur, name: str, root: Path, system: str, planted: bool, verifier: bool):
    from psycopg2.extras import execute_values

    verdicts, results, calls = parse_run(root, system, planted)
    models = sorted({c["model"] for c in calls}) or [None]
    pv = (verdicts[0].get("prompt_versions") if verdicts else None) or {}
    frozen = Path(root).parent / "FROZEN.txt"
    started = min((c["call_time"] for c in calls if c.get("call_time")), default=None)
    run_id = replace_run(cur, name, kind="karnataka", system=system, planted=planted, verifier=verifier,
                         model=", ".join(m for m in models if m) or None, started_at=started, prompt_versions=pv,
                         rules_hash=pv.get("rules"), path=str(root), notes=("see FROZEN.txt" if frozen.exists() else None))
    version = "planted" if planted else "real"
    vrows = [verdict_row(run_id, v, version) for v in verdicts]
    vcols = "run_id, claim_id, crop_variant, claim_version, census_code_2011, eval_id, label, rule_label_final, reason, " \
            "explanation, verifier, check_status, rounds, seconds, reused_from, cited_call_ids, judge_errors, rule_checks, prompt_versions"
    ids = execute_values(cur, f"INSERT INTO verdict ({vcols}) VALUES %s ON CONFLICT (run_id, claim_id, crop_variant) DO NOTHING "
                              "RETURNING verdict_id, claim_id, crop_variant", vrows, page_size=500, fetch=True)
    vid = {(c, cv): i for i, c, cv in ids}
    from psycopg2.extras import Json

    erows = []
    for v in verdicts:
        base, _, crop = v["claim_id"].partition("~")
        i = vid.get((base, crop))
        for e in v.get("evidence") or []:
            erows.append((i, e.get("call_id"), e.get("tool"), Json(e.get("args")), Json(e.get("value")), e.get("units"),
                          Json(e.get("years")), e.get("source"), e.get("auto")))
    if erows:
        execute_values(cur, "INSERT INTO evidence (verdict_id, call_id, tool, args, value, units, years, source, auto) VALUES %s",
                       erows, page_size=1000)
    drows, urows = [], []
    for r in results:
        code = int(r["census_code_2011"])
        drows.append((run_id, code, to_int(r.get("n_claims")), to_int(r.get("supported")), to_int(r.get("contradicted")),
                      to_int(r.get("not_enough_evidence")), to_num(r.get("freshness_score")), r.get("confidence"),
                      to_int(r.get("claim_errors")), to_int(r.get("checks_run")), to_num(r.get("seconds")), Json(r.get("prompt_versions"))))
        urows += [(run_id, code, u.get("claim_id"), u.get("update"), u.get("source"), u.get("same_as"), u.get("rejected_text"))
                  for u in r.get("draft_updates") or []]
    if drows:
        execute_values(cur, "INSERT INTO district_result (run_id, census_code_2011, n_claims, supported, contradicted, "
                            "not_enough_evidence, freshness_score, confidence, claim_errors, checks_run, seconds, prompt_versions) "
                            "VALUES %s", drows)
    if urows:
        execute_values(cur, "INSERT INTO draft_update (run_id, census_code_2011, claim_id, update_text, source, same_as, rejected_text) "
                       "VALUES %s", urows,
                       page_size=1000)
    crows = [(run_id, c.get("time") or None, c.get("stage"), c.get("system"), to_int(c.get("census_code_2011")), c.get("claim_id"),
              c.get("agent"), c.get("prompt_version"), c.get("model"), to_int(c.get("input_tokens")), to_int(c.get("output_tokens")),
              to_num(c.get("seconds")), (c.get("ok") == "True")) for c in calls]
    if crows:
        execute_values(cur, "INSERT INTO llm_call (run_id, call_time, stage, system, census_code_2011, claim_id, agent, "
                            "prompt_version, model, input_tokens, output_tokens, seconds, ok) VALUES %s", crows, page_size=2000)
    print(f"run {name}: {len(vrows)} verdicts, {len(erows)} evidence rows, {len(drows)} districts, {len(urows)} draft updates, "
          f"{len(crows)} LLM calls")


def load_eval(cur, run_dir: Path, keys_dir: Path):
    from psycopg2.extras import execute_values

    keys_dir, run_dir = Path(keys_dir), Path(run_dir)
    cur.execute("DELETE FROM answer_key")
    items = read_csv(keys_dir / "eval_set_draft.csv")
    cur.execute("DELETE FROM eval_prediction")
    cur.execute("DELETE FROM eval_item")
    execute_values(cur, "INSERT INTO eval_item (eval_id, claim_id, source, census_code_2011, plan_id, state, rule_type, claim_type, "
                        "error_type, expected_label, expected_reason, statement) VALUES %s",
                   [(i["eval_id"], i["claim_id"], i["source"], to_int(i["census_code_2011"]), i["plan_id"], i["state"], i["rule_type"],
                     i["claim_type"], i["error_type"] or None, i["expected_label"] or None, i["expected_reason"] or None,
                     i["statement"]) for i in items])
    n_keys = 0
    for key, fn in KEYS.items():
        p = keys_dir / fn
        if not p.exists():
            continue
        rows = read_csv(p)
        label_col = "label" if "label" in rows[0] else "final_label"
        ids = {i["eval_id"] for i in items}
        execute_values(cur, "INSERT INTO answer_key (key_name, eval_id, claim_id, claim_type, label, basis, n_labellers, source) VALUES %s",
                       [(key, r["eval_id"], r.get("claim_id"), r.get("claim_type"), LABELS[r[label_col]], r.get("basis"),
                         to_int(r.get("n_labellers")), r.get("source")) for r in rows if r["eval_id"] in ids])
        n_keys += len(rows)
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8")) if (run_dir / "run_info.json").exists() else {}
    preds = read_csv(run_dir / "predictions.csv")
    cf = eval_code_final(run_dir / "E4/eval/verdicts_agents.jsonl")
    n_pred = 0
    for system in ("E1_rules", "E2_single_llm", "E3_agents_no_verifier", "E4_full"):
        rid = replace_run(cur, f"eval_{run_dir.name}_{system}", kind="eval", system=system, planted=False,
                          verifier=system == "E4_full", model=info.get("model"), path=str(run_dir), notes=f"onset {info.get('onset')}")
        rows = [p for p in preds if p["system"] == system and p.get("run_id", "0") in ("0", "")]
        execute_values(cur, "INSERT INTO eval_prediction (run_id, eval_id, label, reason, latency_s, citations_valid, parse_error, "
                            "n_checks, verifier, rule_label_final, cited_ids, explanation) VALUES %s",
                       [(rid, p["claim_id"], LABELS[p["label"]], p.get("reason") or None, to_num(p.get("latency_s")),
                         p.get("citations_valid") or None, p.get("parse_error") or None, to_int(p.get("n_checks")),
                         p.get("verifier") or None, cf.get(p["claim_id"]) if system == "E4_full" else None,
                         p.get("cited_ids") or None, p.get("explanation") or None) for p in rows])
        n_pred += len(rows)
    print(f"eval: {len(items)} items, {n_keys} answer-key rows, {n_pred} predictions")


def _nums(text) -> list[float]:
    """'[0.43, 0.67]' -> [0.43, 0.67]."""
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", text or "")]


def parse_karnataka_labels(folder: Path):
    """(items, scores, by_type) rows from the folder written by scoring/p5_karnataka_labels.py."""
    folder = Path(folder)
    items = [(r["item_id"], r.get("claim_id"), r.get("rule_type"), LABELS[r["label"]], r.get("basis"), to_int(r.get("n_labellers")))
             for r in read_csv(folder / "final_labels.csv")]
    scores = []
    for seq, r in enumerate(read_csv(folder / "system_scores.csv"), start=1):
        a, b = (_nums(r.get("accuracy_ci")) + [None, None])[:2], (_nums(r.get("answered_only_ci")) + [None, None])[:2]
        scores.append((seq, r["system"], to_int(r["n_claims"]), to_num(r["accuracy"]), a[0], a[1], to_num(r.get("macro_f1")),
                       to_int(r.get("answered")), to_num(r.get("coverage")), to_int(r.get("answered_correct")),
                       to_num(r.get("answered_only_accuracy")), b[0], b[1], to_int(r.get("wrong_confident")),
                       to_int(r.get("abstained_but_gold_had_answer"))))
    by_type = []
    p = folder / "scores_by_claim_type.csv"
    if p.exists():
        by_type = [(r["rule_type"], r["system"], to_int(r["n"]), to_num(r["accuracy"]), to_int(r.get("answered")),
                    to_num(r.get("answered_only_accuracy"))) for r in read_csv(p)]
    return items, scores, by_type


def load_karnataka_labels(cur, folder: Path):
    from psycopg2.extras import execute_values

    items, scores, by_type = parse_karnataka_labels(folder)
    for t in ("karnataka_label_by_type", "karnataka_label_score", "karnataka_label_item"):
        cur.execute(f"DELETE FROM {t}")
    execute_values(cur, "INSERT INTO karnataka_label_item (item_id, claim_id, rule_type, label, basis, n_labellers) VALUES %s", items)
    execute_values(cur, "INSERT INTO karnataka_label_score (seq, system, n_claims, accuracy, accuracy_lo, accuracy_hi, macro_f1, answered, "
                        "coverage, answered_correct, answered_only_accuracy, answered_only_lo, answered_only_hi, wrong_confident, "
                        "abstained_but_gold_had_answer) VALUES %s", scores)
    if by_type:
        execute_values(cur, "INSERT INTO karnataka_label_by_type (rule_type, system, n, accuracy, answered, answered_only_accuracy) VALUES %s", by_type)
    print(f"karnataka hand labels: {len(items)} labelled claims, {len(scores)} systems, {len(by_type)} by-type rows")


def parse_phase3(folder: Path):
    """(scores, curve, stability, pairwise) rows from the folder written by scoring/p5_phase3.py."""
    folder = Path(folder)
    scores = []
    for seq, r in enumerate(read_csv(folder / "phase3_system_scores.csv"), start=1):
        a, b = (_nums(r.get("accuracy_ci")) + [None, None])[:2], (_nums(r.get("answered_only_ci")) + [None, None])[:2]
        scores.append((seq, r["system"], to_int(r["n_claims"]), to_num(r["accuracy"]), a[0], a[1], to_int(r.get("answered")),
                       to_num(r.get("coverage")), to_int(r.get("answered_correct")), to_num(r.get("answered_only_accuracy")),
                       b[0], b[1], to_int(r.get("wrong_confident"))))
    curve = []
    for seq, r in enumerate(read_csv(folder / "phase3_confidence_curve.csv"), start=1):
        b = (_nums(r.get("ci")) + [None, None])[:2]
        curve.append((seq, r["version"], to_num(r.get("tau")), to_int(r.get("answered")), to_num(r.get("coverage")), to_int(r.get("correct")),
                      to_num(r.get("answered_only_accuracy")), b[0], b[1], to_int(r.get("wrong_confident"))))
    stability = [(r["version"], to_int(r["claims"]), to_int(r["all_3_tries_identical"]), to_int(r["t0_equals_all_tries"]))
                 for r in read_csv(folder / "phase3_stability.csv")]
    pairwise = []
    p = folder / "phase3_pairwise_mcnemar.csv"
    if p.exists():
        pairwise = [(r["system_1"], r["system_2"], to_int(r["a_right_b_wrong"]), to_int(r["a_wrong_b_right"]), to_num(r["p"])) for r in read_csv(p)]
    return scores, curve, stability, pairwise


def load_phase3(cur, folder: Path):
    from psycopg2.extras import execute_values

    scores, curve, stability, pairwise = parse_phase3(folder)
    for t in ("phase3_pairwise", "phase3_stability", "phase3_curve", "phase3_score"):
        cur.execute(f"DELETE FROM {t}")
    execute_values(cur, "INSERT INTO phase3_score (seq, system, n_claims, accuracy, accuracy_lo, accuracy_hi, answered, coverage, answered_correct, "
                        "answered_only_accuracy, answered_only_lo, answered_only_hi, wrong_confident) VALUES %s", scores)
    execute_values(cur, "INSERT INTO phase3_curve (seq, version, tau, answered, coverage, correct, answered_only_accuracy, answered_only_lo, "
                        "answered_only_hi, wrong_confident) VALUES %s", curve)
    execute_values(cur, "INSERT INTO phase3_stability (version, claims, all_3_tries_identical, t0_equals_all_tries) VALUES %s", stability)
    if pairwise:
        execute_values(cur, "INSERT INTO phase3_pairwise (system_1, system_2, a_right_b_wrong, a_wrong_b_right, p) VALUES %s", pairwise)
    print(f"phase 3: {len(scores)} systems, {len(curve)} curve points, {len(stability)} stability rows, {len(pairwise)} pairwise tests")


def parse_p2_windows(folder: Path):
    """(windows, rq2) rows from Person 2's results, read unchanged.

    claim_level_results.csv     one row per window: compatibility 1981-2010 vs 2011-2025, status, RQ2 shift and test result
    rq2_overall_comparison.csv  RQ2 headline per analysis set
    verified_sowing_claims.csv  Person 3's windows (census code, window text, start/end day) joined on claim_id
    """
    folder = Path(folder)
    p3 = {r["claim_id"]: r for r in read_csv(folder / "verified_sowing_claims.csv")}
    windows, missing = [], 0
    for r in read_csv(folder / "claim_level_results.csv"):
        v = p3.get(r["claim_id"], {})
        missing += not v
        windows.append((r["claim_id"], r.get("plan_id"), r.get("state"), r.get("district_name"), to_int(v.get("census_code_2011")),
                        r.get("crop_plan"), r.get("crop_data_name") or None, v.get("window_text") or None,
                        to_int(v.get("start_doy")), to_int(v.get("end_doy")),
                        to_int(r.get("hist_eval_years_1981_2010")), to_num(r.get("hist_joint_compat_pct")),
                        to_int(r.get("recent_eval_years_2011_2025")), to_num(r.get("recent_joint_compat_pct")),
                        to_num(r.get("change_pp")), r.get("compatibility_status") or None,
                        to_int(r.get("selected_shift_days")), to_num(r.get("train_orig_joint_pct")), to_num(r.get("train_sel_joint_pct")),
                        to_num(r.get("orig_test_joint_pct")), to_num(r.get("sel_test_joint_pct")), to_num(r.get("test_imp_pp"))))
    if missing:
        print(f"warning: {missing} P2 windows have no match in verified_sowing_claims.csv (no census code, not on the map)")
    rq2 = [(r["analysis_set"], to_int(r["total_claims"]), to_num(r["mean_train_orig_joint_pct"]), to_num(r["mean_train_sel_joint_pct"]),
            to_num(r["mean_train_imp_pp"]), to_num(r["mean_test_orig_joint_pct"]), to_num(r["mean_test_sel_joint_pct"]),
            to_num(r["mean_test_imp_pp"]), to_num(r["ci_95_low_pp"]), to_num(r["ci_95_high_pp"]), to_num(r["wilcoxon_p"]),
            to_int(r["claims_improved_test"]), to_int(r["claims_worsened_test"]), to_int(r["claims_unchanged_test"]),
            to_int(r["selected_shift_0"]), to_int(r["selected_shift_neg"]), to_int(r["selected_shift_pos"]))
           for r in read_csv(folder / "rq2_overall_comparison.csv")]
    return windows, rq2


def load_p2_windows(cur, folder: Path):
    from psycopg2.extras import execute_values

    windows, rq2 = parse_p2_windows(folder)
    cur.execute("DELETE FROM sowing_window_compat")
    cur.execute("DELETE FROM sowing_window_rq2")
    execute_values(cur, "INSERT INTO sowing_window_compat (claim_id, plan_id, state, district_name, census_code_2011, crop_plan, crop_data_name, "
                        "window_text, start_doy, end_doy, hist_years, hist_compat_pct, recent_years, recent_compat_pct, change_pp, status, "
                        "shift_days, train_orig_pct, train_shifted_pct, test_orig_pct, test_shifted_pct, test_change_pp) VALUES %s", windows)
    execute_values(cur, "INSERT INTO sowing_window_rq2 (analysis_set, n_windows, train_orig_pct, train_shifted_pct, train_change_pp, test_orig_pct, "
                        "test_shifted_pct, test_change_pp, ci_low_pp, ci_high_pp, wilcoxon_p, improved, worsened, unchanged, shift_zero, "
                        "shift_earlier, shift_later) VALUES %s", rq2)
    print(f"P2 sowing windows: {len(windows)} windows, {len(rq2)} RQ2 rows")


# ----------------------------------------------------------------------------- dry run
def dry_run(a):
    if a.alias and a.p1:
        names = [r["district_name"] for r in read_csv(Path(a.p1) / "districts.csv")]
        alias = build_alias(Path(a.alias), names)
        print(f"alias: {len(alias)} rows, {len({r['census_code_2011'] for r in alias})} census codes, "
              f"{sum(r['district_name'] is None for r in alias)} without geometry")
        names_by_code = canonical_names(alias)
    else:
        alias, names_by_code = [], {}
    if a.claims:
        rows, planted = parse_claims(Path(a.claims), names_by_code, set(a.states) if a.states else None)
        print(f"claims: {len(rows)} rows, planted by diff: {len(planted)}, "
              f"claims without district name: {sum(r[5] is None for r in rows)}")
    for name, root in a.run or []:
        system, planted, _ = run_kind(name)
        v, res, calls = parse_run(Path(root), system, planted)
        ev = sum(len(x.get("evidence") or []) for x in v)
        print(f"run {name}: {len(v)} verdicts, {ev} evidence rows, {len(res)} districts, {len(calls)} LLM calls")
    if a.karnataka_labels:
        items, scores, by_type = parse_karnataka_labels(Path(a.karnataka_labels))
        print(f"karnataka hand labels: {len(items)} labelled claims, {len(scores)} systems, {len(by_type)} by-type rows")
    if a.phase3:
        sc, cu, st_, pw = parse_phase3(Path(a.phase3))
        print(f"phase 3: {len(sc)} systems, {len(cu)} curve points, {len(st_)} stability rows, {len(pw)} pairwise tests")
    if a.p2_windows:
        w, rq2 = parse_p2_windows(Path(a.p2_windows))
        print(f"P2 sowing windows: {len(w)} windows, {len(rq2)} RQ2 rows")
    if a.eval:
        preds = read_csv(Path(a.eval) / "predictions.csv")
        cf = eval_code_final(Path(a.eval) / "E4/eval/verdicts_agents.jsonl")
        print(f"eval: {len(preds)} predictions, {len(cf)} E4 code-final labels")


def run_kind(name: str):
    """Run name -> (verdict file system name, planted, verifier)."""
    if "planted" in name:
        return "agents_planted", True, True
    if "noverifier" in name or "no_verifier" in name:
        return "agents_noverifier", False, False
    return "agents", False, True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schema", action="store_true")
    ap.add_argument("--p1", help="folder with Person 1's CSV files (EL_data_access/data)")
    ap.add_argument("--alias", help="district_crosswalk.csv")
    ap.add_argument("--claims", help="folder with claims/ and claims_planted/ (or claims/ itself)")
    ap.add_argument("--states", nargs="*", help="only load claims of these states (default all)")
    ap.add_argument("--run", nargs=2, action="append", metavar=("NAME", "FOLDER"),
                    help="Karnataka run folder, e.g. --run ka_normal runs/ka_normal (names with 'planted' / 'noverifier' pick the system)")
    ap.add_argument("--eval", help="evaluation run folder with predictions.csv, e.g. runs/30sep")
    ap.add_argument("--keys", help="folder with the P3 answer keys and eval_set_draft.csv")
    ap.add_argument("--karnataka-labels", help="folder written by scoring/p5_karnataka_labels.py (final_labels.csv, system_scores.csv, ...)")
    ap.add_argument("--phase3", help="folder written by scoring/p5_phase3.py (phase3_system_scores.csv, phase3_confidence_curve.csv, ...)")
    ap.add_argument("--p2-windows", help="folder with Person 2's claim_level_results.csv, rq2_overall_comparison.csv and P3's verified_sowing_claims.csv")
    ap.add_argument("--dry-run", action="store_true", help="parse the files and print row counts, no database")
    a = ap.parse_args(argv)
    if a.dry_run:
        return dry_run(a)
    con = connect()
    try:
        with con, con.cursor() as cur:
            if a.schema:
                run_sql_files(cur)
            if a.p1:
                load_p1(cur, Path(a.p1))
            if a.alias:
                load_alias(cur, Path(a.alias))
            if a.claims:
                load_claims(cur, Path(a.claims), set(a.states) if a.states else None)
            for name, root in a.run or []:
                system, planted, verifier = run_kind(name)
                load_run(cur, name, Path(root), system, planted, verifier)
            if a.eval:
                if not a.keys:
                    sys.exit("--eval needs --keys")
                load_eval(cur, Path(a.eval), Path(a.keys))
            if a.karnataka_labels:
                load_karnataka_labels(cur, Path(a.karnataka_labels))
            if a.phase3:
                load_phase3(cur, Path(a.phase3))
            if a.p2_windows:
                load_p2_windows(cur, Path(a.p2_windows))
    finally:
        con.close()


if __name__ == "__main__":
    main()
