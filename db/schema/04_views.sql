-- Views the dashboard (and any SQL user) reads. Create after 01-03.

-- ---------- rainfall (June-September) ----------
CREATE MATERIALIZED VIEW IF NOT EXISTS mv_jjas_rainfall AS
SELECT district_name,
       EXTRACT(YEAR FROM log_date)::integer AS year,
       SUM(rainfall_mm)                     AS jjas_mm
FROM daily_rainfall
WHERE EXTRACT(MONTH FROM log_date) BETWEEN 6 AND 9
GROUP BY district_name, EXTRACT(YEAR FROM log_date);
CREATE UNIQUE INDEX IF NOT EXISTS mv_jjas_rainfall_ux ON mv_jjas_rainfall (district_name, year);

-- Old (1981-2010) vs recent (2011-2025) June-September rainfall.
-- deficient_years = recent years below 80% of the old mean.
CREATE OR REPLACE VIEW v_rainfall_rule AS
WITH base AS (
    SELECT district_name,
           AVG(jjas_mm) FILTER (WHERE year BETWEEN 1981 AND 2010) AS old_mean,
           AVG(jjas_mm) FILTER (WHERE year BETWEEN 2011 AND 2025) AS recent_mean
    FROM mv_jjas_rainfall
    GROUP BY district_name
)
SELECT b.district_name,
       ROUND(b.old_mean, 1)    AS old_mean_mm,
       ROUND(b.recent_mean, 1) AS recent_mean_mm,
       ROUND(100.0 * (b.recent_mean / NULLIF(b.old_mean, 0) - 1), 1) AS change_pct,
       (SELECT COUNT(*) FROM mv_jjas_rainfall m
         WHERE m.district_name = b.district_name
           AND m.year BETWEEN 2011 AND 2025
           AND m.jjas_mm < 0.8 * b.old_mean)                        AS deficient_years
FROM base b;

-- ---------- district map: one row per district per run ----------
CREATE OR REPLACE VIEW v_district_map AS
SELECT dr.run_id,
       r.name                AS run_name,
       r.system,
       r.planted,
       dr.census_code_2011,
       c.district_name,
       c.state,
       dr.n_claims,
       dr.supported,
       dr.contradicted,
       dr.not_enough_evidence,
       dr.freshness_score,
       dr.confidence,
       ROUND(100.0 * dr.contradicted / NULLIF(dr.n_claims, 0), 1) AS contradicted_pct,
       rr.change_pct         AS rainfall_change_pct,
       ST_SimplifyPreserveTopology(d.geom, 0.01) AS geom
FROM district_result dr
JOIN run r                    ON r.run_id = dr.run_id
LEFT JOIN v_district_code c   ON c.census_code_2011 = dr.census_code_2011
LEFT JOIN districts d         ON d.district_name = c.district_name
LEFT JOIN v_rainfall_rule rr  ON rr.district_name = c.district_name;

-- ---------- claim detail: claim + verdict + evidence count ----------
CREATE OR REPLACE VIEW v_claim_detail AS
SELECT v.run_id,
       r.name            AS run_name,
       v.verdict_id,
       c.claim_id,
       v.crop_variant,
       c.claim_version,
       c.census_code_2011,
       c.district_name,
       c.claim_type,
       c.statement,
       c.page,
       c.check_status,
       v.label,
       v.rule_label_final,
       v.reason,
       v.explanation,
       v.verifier,
       v.rounds,
       v.reused_from,
       v.seconds,
       (SELECT COUNT(*) FROM evidence e WHERE e.verdict_id = v.verdict_id) AS n_evidence
FROM verdict v
JOIN run r   ON r.run_id = v.run_id
JOIN claim c ON c.claim_id = v.claim_id AND c.claim_version = v.claim_version;

-- ---------- run summary ----------
CREATE OR REPLACE VIEW v_run_summary AS
SELECT r.run_id,
       r.name,
       r.kind,
       r.system,
       r.planted,
       r.verifier,
       r.model,
       COUNT(v.verdict_id)                                         AS verdicts,
       COUNT(*) FILTER (WHERE v.label = 'supported')               AS supported,
       COUNT(*) FILTER (WHERE v.label = 'contradicted')            AS contradicted,
       COUNT(*) FILTER (WHERE v.label = 'not_enough_evidence')     AS not_enough_evidence,
       COUNT(*) FILTER (WHERE v.verifier = 'disputed')             AS disputed,
       COUNT(*) FILTER (WHERE v.reused_from IS NOT NULL)           AS reused,
       ROUND(AVG(v.rounds), 2)                                     AS mean_rounds,
       ROUND(COALESCE(SUM(v.seconds), 0) / 3600.0, 2)              AS verdict_hours,
       COALESCE(MAX(lc.calls), 0)                                  AS llm_calls,
       COALESCE(MAX(lc.input_tokens), 0)                           AS input_tokens,
       COALESCE(MAX(lc.output_tokens), 0)                          AS output_tokens
FROM run r
LEFT JOIN verdict v ON v.run_id = r.run_id
LEFT JOIN (SELECT run_id, COUNT(*) AS calls, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens
           FROM llm_call GROUP BY run_id) lc ON lc.run_id = r.run_id
GROUP BY r.run_id, r.name, r.kind, r.system, r.planted, r.verifier, r.model;

-- ---------- planted errors caught ----------
-- Karnataka planted runs: a planted claim is caught if any of its verdicts is "contradicted".
-- caught_code_final: same, with the code rule check as the last word on "disputed" verdicts.
-- Eval runs: eval items with source = planted, by error type.
CREATE OR REPLACE VIEW v_planted_catch AS
SELECT r.run_id,
       r.name                                          AS run_name,
       p.source,
       p.error_type,
       COUNT(*)                                        AS n,
       COUNT(*) FILTER (WHERE pv.caught)               AS caught_as_run,
       COUNT(*) FILTER (WHERE pv.caught_code_final)    AS caught_code_final,
       COUNT(*) FILTER (WHERE pv.n_verdicts = 0)       AS no_verdict
FROM run r
JOIN planted_error p
  ON p.source = 'diff'
 AND EXISTS (SELECT 1 FROM district_result dr
             WHERE dr.run_id = r.run_id AND dr.census_code_2011 = p.census_code_2011)
CROSS JOIN LATERAL (
    SELECT COALESCE(BOOL_OR(v.label = 'contradicted'), false)                              AS caught,
           COALESCE(BOOL_OR(COALESCE(v.rule_label_final, v.label) = 'contradicted'), false) AS caught_code_final,
           COUNT(v.verdict_id)                                                              AS n_verdicts
    FROM verdict v
    WHERE v.run_id = r.run_id AND v.claim_id = p.claim_id AND v.claim_version = 'planted'
) pv
WHERE r.kind = 'karnataka' AND r.planted
GROUP BY r.run_id, r.name, p.source, p.error_type
UNION ALL
SELECT r.run_id,
       r.name,
       'p3_key'::text,
       i.error_type,
       COUNT(*),
       COUNT(*) FILTER (WHERE ep.label = 'contradicted'),
       COUNT(*) FILTER (WHERE COALESCE(ep.rule_label_final, ep.label) = 'contradicted'),
       0::bigint
FROM run r
JOIN eval_prediction ep ON ep.run_id = r.run_id
JOIN eval_item i        ON i.eval_id = ep.eval_id AND i.source = 'planted'
WHERE r.kind = 'eval'
GROUP BY r.run_id, r.name, i.error_type;

-- ---------- accuracy of the evaluation systems on each answer key ----------
CREATE OR REPLACE VIEW v_eval_accuracy AS
SELECT r.run_id,
       r.name                                                   AS run_name,
       r.system,
       k.key_name,
       COUNT(*)                                                 AS n,
       COUNT(*) FILTER (WHERE ep.label = k.label)               AS correct,
       ROUND(100.0 * COUNT(*) FILTER (WHERE ep.label = k.label) / COUNT(*), 1) AS accuracy_pct,
       COUNT(*) FILTER (WHERE ep.label = 'not_enough_evidence') AS abstained,
       COUNT(*) FILTER (WHERE ep.label <> 'not_enough_evidence' AND ep.label <> k.label) AS wrong_confident
FROM answer_key k
JOIN eval_prediction ep ON ep.eval_id = k.eval_id
JOIN run r              ON r.run_id = ep.run_id
GROUP BY r.run_id, r.name, r.system, k.key_name;
