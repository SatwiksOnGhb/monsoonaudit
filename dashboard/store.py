"""Database access for the dashboard. Every function reads one view or table from db/schema (Karnataka only).

Connection: EL_DB_HOST, EL_DB_PORT, EL_DB_NAME (default EL), EL_DB_USER, EL_DB_PASSWORD, EL_DB_SSLMODE (set to require for a hosted database) (or PG* variables / .pgpass).
"""
from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path

import pandas as pd
import streamlit as st

STATE = "Karnataka"


@st.cache_resource
def _conn():
    import psycopg2

    kw = {k: v for k, v in {"host": os.environ.get("EL_DB_HOST"), "port": os.environ.get("EL_DB_PORT"),
                            "dbname": os.environ.get("EL_DB_NAME", "EL"), "user": os.environ.get("EL_DB_USER"),
                            "password": os.environ.get("EL_DB_PASSWORD"), "sslmode": os.environ.get("EL_DB_SSLMODE")}.items() if v}
    c = psycopg2.connect(connect_timeout=15, keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=3, **kw)
    c.autocommit = True  # read-only dashboard: never leave a transaction open
    return c


def q(sql: str, params=None) -> pd.DataFrame:
    import psycopg2

    for attempt in (0, 1):  # a hosted DB closes idle connections: reconnect once and retry
        try:
            cur = _conn().cursor()
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            cur.close()
            break
        except (psycopg2.InterfaceError, psycopg2.OperationalError):
            if attempt:
                raise
            _conn.clear()
    df = pd.DataFrame(rows, columns=cols)
    for c in df.columns:  # psycopg2 returns numeric as Decimal; charts and arithmetic need float
        if df[c].dtype == object and df[c].map(lambda v: isinstance(v, Decimal)).any():
            df[c] = df[c].map(lambda v: float(v) if isinstance(v, Decimal) else v).astype(float)
    return df


@st.cache_data(ttl=300)
def runs() -> pd.DataFrame:
    """Karnataka runs, newest first."""
    return q("SELECT run_id, name, system, planted, verifier, model FROM run WHERE kind = 'karnataka' ORDER BY run_id DESC")


@st.cache_data(ttl=300)
def district_map(run_id: int) -> pd.DataFrame:
    return q("""SELECT census_code_2011, district_name, n_claims, supported, contradicted, not_enough_evidence,
                       freshness_score, confidence, contradicted_pct, rainfall_change_pct
                FROM v_district_map WHERE run_id = %s AND state = %s ORDER BY district_name""", (run_id, STATE))


@st.cache_data(ttl=300)
def district_geojson(run_id: int) -> dict:
    """Karnataka districts of one run as a GeoJSON FeatureCollection with the map metrics as properties."""
    cur = _conn().cursor()
    cur.execute("""SELECT district_name, census_code_2011, freshness_score, confidence, contradicted_pct, rainfall_change_pct,
                          n_claims, ST_AsGeoJSON(geom) FROM v_district_map
                   WHERE run_id = %s AND state = %s AND geom IS NOT NULL""", (run_id, STATE))
    feats = []
    for name, code, fr, conf, cp, rc, n, g in cur.fetchall():
        feats.append({"type": "Feature", "geometry": json.loads(g),
                      "properties": {"district_name": name, "census_code_2011": code,
                                     "freshness_score": None if fr is None else float(fr), "confidence": conf,
                                     "contradicted_pct": None if cp is None else float(cp),
                                     "rainfall_change_pct": None if rc is None else float(rc), "n_claims": n}})
    cur.close()
    return {"type": "FeatureCollection", "features": feats}


@st.cache_data(ttl=300)
def claims(run_id: int, census_code: int) -> pd.DataFrame:
    return q("""SELECT verdict_id, claim_id, crop_variant, claim_type, statement, label, rule_label_final, reason, verifier,
                       rounds, explanation, n_evidence, page
                FROM v_claim_detail WHERE run_id = %s AND census_code_2011 = %s ORDER BY page, claim_id, crop_variant""",
             (run_id, census_code))


@st.cache_data(ttl=300)
def evidence(verdict_id: int) -> pd.DataFrame:
    return q("""SELECT call_id, tool, args::text AS args, value::text AS value, units, years::text AS years, source
                FROM evidence WHERE verdict_id = %s ORDER BY evidence_id""", (verdict_id,))


@st.cache_data(ttl=300)
def drafts(run_id: int, census_code: int) -> pd.DataFrame:
    return q("SELECT claim_id, update_text, source, same_as FROM draft_update WHERE run_id = %s AND census_code_2011 = %s ORDER BY draft_id",
             (run_id, census_code))


@st.cache_data(ttl=300)
def rainfall(district_name: str) -> pd.DataFrame:
    return q("SELECT year, jjas_mm FROM mv_jjas_rainfall WHERE district_name = %s ORDER BY year", (district_name,))


@st.cache_data(ttl=300)
def rainfall_rule(district_name: str) -> pd.DataFrame:
    return q("SELECT old_mean_mm, recent_mean_mm, change_pct, deficient_years FROM v_rainfall_rule WHERE district_name = %s",
             (district_name,))


@st.cache_data(ttl=300)
def run_summary() -> pd.DataFrame:
    return q("""SELECT name, system, planted, verifier, model, verdicts, supported, contradicted, not_enough_evidence, disputed,
                       reused, mean_rounds, verdict_hours, llm_calls FROM v_run_summary WHERE kind = 'karnataka' ORDER BY run_id""")


@st.cache_data(ttl=300)
def eval_accuracy() -> pd.DataFrame:
    return q("SELECT system, key_name, n, correct, accuracy_pct, abstained, wrong_confident FROM v_eval_accuracy ORDER BY key_name, system")


@st.cache_data(ttl=300)
def planted_catch() -> pd.DataFrame:
    return q("""SELECT run_name, source, error_type, n, caught_as_run, caught_code_final, no_verdict
                FROM v_planted_catch ORDER BY source, run_name, error_type""")


def _q_or_empty(sql: str, columns: list[str]) -> pd.DataFrame:
    """Like q(), but an empty table with these columns when the table does not exist yet (database set up before db/schema/06)."""
    import psycopg2

    try:
        return q(sql)
    except psycopg2.errors.UndefinedTable:
        return pd.DataFrame(columns=columns)


@st.cache_data(ttl=300)
def karnataka_label_scores() -> pd.DataFrame:
    """Accuracy of each Karnataka system against the hand labels (one row per system; empty until labels are loaded)."""
    return _q_or_empty("""SELECT system, n_claims, accuracy, accuracy_lo, accuracy_hi, macro_f1, answered, coverage, answered_correct,
                                 answered_only_accuracy, answered_only_lo, answered_only_hi, wrong_confident, abstained_but_gold_had_answer
                          FROM karnataka_label_score ORDER BY seq""",
                        ["system", "n_claims", "accuracy", "accuracy_lo", "accuracy_hi", "macro_f1", "answered", "coverage", "answered_correct",
                         "answered_only_accuracy", "answered_only_lo", "answered_only_hi", "wrong_confident", "abstained_but_gold_had_answer"])


@st.cache_data(ttl=300)
def karnataka_label_by_type() -> pd.DataFrame:
    return _q_or_empty("SELECT rule_type, system, n, accuracy, answered, answered_only_accuracy FROM karnataka_label_by_type ORDER BY rule_type, system",
                       ["rule_type", "system", "n", "accuracy", "answered", "answered_only_accuracy"])


@st.cache_data(ttl=300)
def karnataka_label_items() -> pd.DataFrame:
    """The hand labels themselves (final label per claim): how many, which labels, one labeller or two."""
    return _q_or_empty("SELECT label, basis, n_labellers, rule_type FROM karnataka_label_item",
                       ["label", "basis", "n_labellers", "rule_type"])


# ----------------------------------------------------------------------------------------------- Phase 3 (versions A, B, C, D on P1's hand labels)
PHASE3_SCORE_COLS = ["system", "n_claims", "accuracy", "accuracy_lo", "accuracy_hi", "answered", "coverage", "answered_correct",
                     "answered_only_accuracy", "answered_only_lo", "answered_only_hi", "wrong_confident"]
PHASE3_CURVE_COLS = ["version", "tau", "answered", "coverage", "correct", "answered_only_accuracy", "answered_only_lo", "answered_only_hi", "wrong_confident"]


@st.cache_data(ttl=300)
def phase3_scores() -> pd.DataFrame:
    """Accuracy of each Phase 3 system and each repeat try against P1's hand labels (empty until phase 3 is loaded)."""
    return _q_or_empty(f"SELECT {', '.join(PHASE3_SCORE_COLS)} FROM phase3_score ORDER BY seq", PHASE3_SCORE_COLS)


@st.cache_data(ttl=300)
def phase3_curve() -> pd.DataFrame:
    return _q_or_empty(f"SELECT {', '.join(PHASE3_CURVE_COLS)} FROM phase3_curve ORDER BY seq", PHASE3_CURVE_COLS)


@st.cache_data(ttl=300)
def phase3_stability() -> pd.DataFrame:
    return _q_or_empty("SELECT version, claims, all_3_tries_identical, t0_equals_all_tries FROM phase3_stability ORDER BY version",
                       ["version", "claims", "all_3_tries_identical", "t0_equals_all_tries"])


@st.cache_data(ttl=300)
def phase3_pairwise() -> pd.DataFrame:
    return _q_or_empty("SELECT system_1, system_2, a_right_b_wrong, a_wrong_b_right, p FROM phase3_pairwise ORDER BY system_1, system_2",
                       ["system_1", "system_2", "a_right_b_wrong", "a_wrong_b_right", "p"])


# ----------------------------------------------------------------------------------------------- Person 2's sowing windows
SOWING_COLS = ["claim_id", "district_name", "census_code_2011", "crop_plan", "window_text", "start_doy", "end_doy", "hist_years", "hist_compat_pct",
               "recent_years", "recent_compat_pct", "change_pp", "status", "shift_days", "test_orig_pct", "test_shifted_pct", "test_change_pp"]


@st.cache_data(ttl=300)
def sowing_windows() -> pd.DataFrame:
    """Person 2's compatibility result for each Karnataka sowing window (empty until loaded with db/load.py --p2-windows)."""
    import psycopg2

    try:
        return q(f"SELECT {', '.join(SOWING_COLS)} FROM sowing_window_compat WHERE state = %s ORDER BY district_name, start_doy", (STATE,))
    except psycopg2.errors.UndefinedTable:
        return pd.DataFrame(columns=SOWING_COLS)


@st.cache_data(ttl=300)
def sowing_rq2() -> pd.DataFrame:
    """RQ2 headline (all four states). Primary set first."""
    return _q_or_empty("""SELECT analysis_set, n_windows, train_orig_pct, train_shifted_pct, train_change_pp, test_orig_pct, test_shifted_pct,
                                 test_change_pp, ci_low_pp, ci_high_pp, wilcoxon_p, improved, worsened, unchanged, shift_zero, shift_earlier, shift_later
                          FROM sowing_window_rq2 ORDER BY analysis_set LIKE 'primary%' DESC, analysis_set""",
                       ["analysis_set", "n_windows", "train_orig_pct", "train_shifted_pct", "train_change_pp", "test_orig_pct", "test_shifted_pct",
                        "test_change_pp", "ci_low_pp", "ci_high_pp", "wilcoxon_p", "improved", "worsened", "unchanged", "shift_zero",
                        "shift_earlier", "shift_later"])


@st.cache_data(ttl=300)
def verifier_effect() -> pd.DataFrame:
    return q("""SELECT claim_id, crop_variant, census_code_2011, label_with_verifier, label_no_verifier, differs
                FROM v_verifier_effect""")


# =====================================================================================================================
# Added for the six-page dashboard. Same rules as above: one read-only query per function, Karnataka only, cached 5 minutes.
# No schema change: everything is built from the existing tables and views (db/schema).
# =====================================================================================================================
KA_DISTRICTS = "(SELECT district_name FROM v_district_code WHERE state = %s)"   # P1 district names of the state
PLAN_LINKS = Path(__file__).with_name("plan_links.csv")


# ----------------------------------------------------------------------------------------------- runs
@st.cache_data(ttl=300)
def run_info(run_id: int) -> pd.DataFrame:
    """One row: run metadata plus counts. `verdicts` = verdict rows (one per claim and crop); `claims_checked` = distinct claims."""
    return q("""SELECT r.run_id, r.name, r.kind, r.system, r.planted, r.verifier, r.model, r.started_at, r.loaded_at, r.rules_hash, r.notes,
                       r.prompt_versions::text AS prompt_versions,
                       s.verdicts, s.supported, s.contradicted, s.not_enough_evidence, s.disputed, s.reused, s.mean_rounds,
                       s.verdict_hours, s.llm_calls, s.input_tokens, s.output_tokens,
                       (SELECT COUNT(*) FROM district_result dr WHERE dr.run_id = r.run_id) AS districts_in_run,
                       (SELECT COUNT(DISTINCT v.claim_id) FROM verdict v WHERE v.run_id = r.run_id) AS claims_checked
                FROM run r JOIN v_run_summary s ON s.run_id = r.run_id WHERE r.run_id = %s""", (run_id,))


@st.cache_data(ttl=300)
def run_meta() -> pd.DataFrame:
    """Every run (Karnataka and evaluation) with its settings, for the Model Evaluation page."""
    return q("""SELECT r.run_id, r.name, r.kind, r.system, r.planted, r.verifier, r.model, r.started_at, r.loaded_at, r.rules_hash, r.notes,
                       r.prompt_versions::text AS prompt_versions, s.verdicts, s.supported, s.contradicted, s.not_enough_evidence,
                       s.disputed, s.reused, s.mean_rounds, s.verdict_hours, s.llm_calls, s.input_tokens, s.output_tokens
                FROM run r JOIN v_run_summary s ON s.run_id = r.run_id ORDER BY r.run_id""")


# ----------------------------------------------------------------------------------------------- scope and coverage
@st.cache_data(ttl=300)
def district_table(run_id: int) -> pd.DataFrame:
    """One row per Karnataka plan (so also districts the run has not reached). `verdicts` counts verdict rows, not claims."""
    return q("""WITH plans AS (
                    SELECT census_code_2011, MIN(plan_id) AS plan_id, MIN(district_name) AS claim_district, COUNT(*) AS claims_extracted,
                           COUNT(*) FILTER (WHERE check_status = 'checkable')     AS claims_checkable,
                           COUNT(*) FILTER (WHERE check_status = 'nee_by_rule')   AS claims_nee_by_rule,
                           COUNT(*) FILTER (WHERE check_status = 'not_checkable') AS claims_not_checkable
                    FROM claim WHERE state = %s AND claim_version = 'real' GROUP BY census_code_2011),
                vc AS (
                    SELECT census_code_2011, COUNT(DISTINCT claim_id) AS claims_checked, COUNT(*) FILTER (WHERE verifier = 'disputed') AS disputed
                    FROM verdict WHERE run_id = %s GROUP BY census_code_2011)
                SELECT p.census_code_2011, COALESCE(dc.district_name, p.claim_district) AS district_name, p.plan_id,
                       p.claims_extracted, p.claims_checkable, p.claims_nee_by_rule, p.claims_not_checkable,
                       (dr.run_id IS NOT NULL) AS in_run,
                       dr.n_claims AS verdicts, dr.supported, dr.contradicted, dr.not_enough_evidence, dr.freshness_score, dr.confidence,
                       ROUND(100.0 * dr.contradicted / NULLIF(dr.n_claims, 0), 1) AS contradicted_pct,
                       rr.change_pct AS rainfall_change_pct,
                       COALESCE(vc.claims_checked, 0) AS claims_checked, COALESCE(vc.disputed, 0) AS disputed
                FROM plans p
                LEFT JOIN v_district_code dc    ON dc.census_code_2011 = p.census_code_2011
                LEFT JOIN district_result dr    ON dr.run_id = %s AND dr.census_code_2011 = p.census_code_2011
                LEFT JOIN v_rainfall_rule rr    ON rr.district_name = dc.district_name
                LEFT JOIN vc                    ON vc.census_code_2011 = p.census_code_2011
                ORDER BY 2""", (STATE, run_id, run_id))


@st.cache_data(ttl=300)
def district_shapes() -> dict:
    """Karnataka district outlines (2011 boundaries, simplified) as GeoJSON; independent of the run."""
    cur = _conn().cursor()
    cur.execute("""SELECT dc.district_name, dc.census_code_2011, ST_AsGeoJSON(ST_SimplifyPreserveTopology(d.geom, 0.01))
                   FROM v_district_code dc JOIN districts d ON d.district_name = dc.district_name
                   WHERE dc.state = %s AND d.geom IS NOT NULL""", (STATE,))
    feats = [{"type": "Feature", "geometry": json.loads(g), "properties": {"district_name": n, "census_code_2011": int(c)}}
             for n, c, g in cur.fetchall()]
    cur.close()
    return {"type": "FeatureCollection", "features": feats}


@st.cache_data(ttl=300)
def claim_status_counts(run_id: int) -> pd.DataFrame:
    """Real Karnataka claims by check_status; `in_run` = the claim's district has results in this run."""
    return q("""SELECT c.check_status, (dr.census_code_2011 IS NOT NULL) AS in_run, COUNT(*) AS n
                FROM claim c LEFT JOIN district_result dr ON dr.run_id = %s AND dr.census_code_2011 = c.census_code_2011
                WHERE c.state = %s AND c.claim_version = 'real' GROUP BY 1, 2""", (run_id, STATE))


@st.cache_data(ttl=300)
def claim_type_coverage(run_id: int) -> pd.DataFrame:
    """Per claim type, within the districts of this run: extracted, by check_status, and how many have a verdict."""
    return q("""SELECT c.claim_type, COUNT(*) AS extracted,
                       COUNT(*) FILTER (WHERE c.check_status = 'checkable')     AS checkable,
                       COUNT(*) FILTER (WHERE c.check_status = 'nee_by_rule')   AS nee_by_rule,
                       COUNT(*) FILTER (WHERE c.check_status = 'not_checkable') AS not_checkable,
                       COUNT(*) FILTER (WHERE EXISTS (SELECT 1 FROM verdict v WHERE v.run_id = %s AND v.claim_id = c.claim_id
                                                      AND v.claim_version = c.claim_version)) AS with_verdict
                FROM claim c
                WHERE c.state = %s AND c.claim_version = 'real'
                  AND c.census_code_2011 IN (SELECT census_code_2011 FROM district_result WHERE run_id = %s)
                GROUP BY c.claim_type ORDER BY extracted DESC""", (run_id, STATE, run_id))


# ----------------------------------------------------------------------------------------------- plan audit
@st.cache_data(ttl=300)
def audit_rows(run_id: int) -> pd.DataFrame:
    """Every real Karnataka claim, with its verdict in this run when it has one (a claim with several crops has several rows)."""
    return q("""SELECT c.claim_id, c.census_code_2011, c.district_name AS claim_district, c.plan_id, c.claim_type, c.rule_type, c.statement,
                       c.season, c.crop, c.metric, c.value, c.page, c.check_status AS claim_check_status,
                       v.verdict_id, COALESCE(v.crop_variant, '') AS crop_variant, v.label, v.rule_label_final, v.reason, v.verifier,
                       v.check_status AS verdict_check_status, v.rounds, v.reused_from, v.seconds,
                       (SELECT COUNT(*) FROM evidence e WHERE e.verdict_id = v.verdict_id) AS n_evidence
                FROM claim c
                LEFT JOIN verdict v ON v.run_id = %s AND v.claim_id = c.claim_id AND v.claim_version = c.claim_version
                WHERE c.state = %s AND c.claim_version = 'real'
                ORDER BY c.census_code_2011, c.page, c.claim_id, 15""", (run_id, STATE))


@st.cache_data(ttl=300)
def verdict_detail(verdict_id: int) -> pd.DataFrame:
    """The long text and JSON fields of one verdict (loaded only for the selected claim)."""
    return q("""SELECT verdict_id, explanation, cited_call_ids::text AS cited_call_ids, judge_errors::text AS judge_errors,
                       rule_checks::text AS rule_checks, prompt_versions::text AS prompt_versions
                FROM verdict WHERE verdict_id = %s""", (verdict_id,))


@st.cache_data(ttl=300)
def evidence_trail(verdict_id: int) -> pd.DataFrame:
    """All tool calls behind a verdict, in order, with the raw JSON as text."""
    return q("""SELECT call_id, tool, args::text AS args, value::text AS value, units, years::text AS years, source, auto
                FROM evidence WHERE verdict_id = %s ORDER BY evidence_id""", (verdict_id,))


@st.cache_data(ttl=300)
def plan_links() -> pd.DataFrame:
    """Official plan PDF address per Karnataka district (dashboard/plan_links.csv, from the plan list). Not in the database."""
    if not PLAN_LINKS.exists():
        return pd.DataFrame(columns=["census_code_2011", "district", "url"])
    df = pd.read_csv(PLAN_LINKS)
    df = df[df["state"] == STATE]
    return df[["census_code_2011", "district", "url"]].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- rainfall
@st.cache_data(ttl=300)
def jjas_all() -> pd.DataFrame:
    """June-September rainfall per district and year (materialised view mv_jjas_rainfall, not the daily table)."""
    return q(f"""SELECT district_name, year, jjas_mm FROM mv_jjas_rainfall WHERE district_name IN {KA_DISTRICTS}
                 ORDER BY district_name, year""", (STATE,))


@st.cache_data(ttl=300)
def rain_rule_all() -> pd.DataFrame:
    return q(f"""SELECT district_name, old_mean_mm, recent_mean_mm, change_pct, deficient_years FROM v_rainfall_rule
                 WHERE district_name IN {KA_DISTRICTS} ORDER BY district_name""", (STATE,))


@st.cache_data(ttl=300)
def climate_indicators() -> pd.DataFrame:
    """Annual indicators per district (calendar years): wet days, days over 2.5/20/50/100 mm, longest dry spells, observation days."""
    return q(f"""SELECT district_name, year, observation_days, annual_rainfall_mm, wet_days, days_rainfall_2_5mm_or_more AS days_2_5mm,
                        days_20mm_or_more AS days_20mm, days_50mm_or_more AS days_50mm, days_100mm_or_more AS days_100mm,
                        maximum_dry_spell_days AS longest_dry_spell, maximum_monsoon_dry_spell_days AS longest_monsoon_dry_spell
                 FROM annual_climate_indicators WHERE district_name IN {KA_DISTRICTS} ORDER BY district_name, year""", (STATE,))


# ----------------------------------------------------------------------------------------------- crops
@st.cache_data(ttl=300)
def crop_rows() -> pd.DataFrame:
    """Crop records of the Karnataka districts (area, production, yield per district, crop, season and crop year)."""
    return q(f"""SELECT district_name, crop_year, crop_name, season, area, area_unit, production, production_unit, crop_yield, yield_unit
                 FROM crop_records WHERE district_name IN {KA_DISTRICTS}""", (STATE,))


# ----------------------------------------------------------------------------------------------- evaluation
@st.cache_data(ttl=300)
def eval_predictions() -> pd.DataFrame:
    """Prediction and answer-key label of every evaluation system on every keyed item (one row per run, key and item)."""
    return q("""SELECT r.run_id, r.name AS run_name, r.system, k.key_name, k.eval_id, k.label AS gold, ep.label AS pred, ep.verifier,
                       ep.rule_label_final, i.source AS item_source, i.error_type, i.claim_type
                FROM answer_key k
                JOIN eval_prediction ep ON ep.eval_id = k.eval_id
                JOIN run r              ON r.run_id = ep.run_id AND r.kind = 'eval'
                JOIN eval_item i        ON i.eval_id = k.eval_id""")


@st.cache_data(ttl=300)
def verifier_changes() -> pd.DataFrame:
    """Karnataka claims whose label changes when the Verifier is switched off (ka_normal vs ka_noverifier), with the claim text."""
    return q("""SELECT x.claim_id, x.crop_variant, x.census_code_2011, x.label_with_verifier, x.label_no_verifier,
                       c.claim_type, c.statement, c.page
                FROM v_verifier_effect x
                LEFT JOIN claim c ON c.claim_id = x.claim_id AND c.claim_version = 'real'
                WHERE x.differs ORDER BY x.census_code_2011, c.page""")
