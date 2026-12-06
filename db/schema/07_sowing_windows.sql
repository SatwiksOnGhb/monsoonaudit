-- Person 2's sowing-window results (RQ1 rainfall compatibility, RQ2 revised windows), loaded unchanged from P2's files.
-- Filled by:  python db/load.py --p2-windows <folder with claim_level_results.csv, rq2_overall_comparison.csv, verified_sowing_claims.csv>
-- Empty until loaded (the dashboard then shows a "not loaded" state).
--
-- Compatibility of a window in one year: sowing day s = max(monsoon onset, window start); the year counts if s <= window end
-- and no run of 10 or more dry days (< 2.5 mm) falls in days s+1 to s+30. Compatibility = share of years that count.
-- Status (P2's rule): compatible = recent >= 75% and change >= -5 points; less_suitable = change <= -10 points or recent < 50%;
-- moderate_or_stable = the rest.

-- one row per sowing window (P2's primary set: 375 windows, all four states)
CREATE TABLE IF NOT EXISTS sowing_window_compat (
    claim_id               text PRIMARY KEY,
    plan_id                text,
    state                  text,
    district_name          text,
    census_code_2011       integer,
    crop_plan              text,
    crop_data_name         text,
    window_text            text,
    start_doy              integer,
    end_doy                integer,
    hist_years             integer,            -- years evaluated, 1981-2010
    hist_compat_pct        numeric,
    recent_years           integer,            -- years evaluated, 2011-2025
    recent_compat_pct      numeric,
    change_pp              numeric,
    status                 text CHECK (status IN ('compatible', 'moderate_or_stable', 'less_suitable', 'insufficient_evidence')),
    shift_days             integer,            -- RQ2: best shift chosen on 2011-2020 (-14 to +14 days)
    train_orig_pct         numeric,
    train_shifted_pct      numeric,
    test_orig_pct          numeric,            -- RQ2: unseen years 2021-2025
    test_shifted_pct       numeric,
    test_change_pp         numeric
);
CREATE INDEX IF NOT EXISTS sowing_window_compat_ix ON sowing_window_compat (state, census_code_2011);

-- RQ2 headline (one row per analysis set: primary and sensitivity)
CREATE TABLE IF NOT EXISTS sowing_window_rq2 (
    analysis_set           text PRIMARY KEY,
    n_windows              integer,
    train_orig_pct         numeric,
    train_shifted_pct      numeric,
    train_change_pp        numeric,
    test_orig_pct          numeric,
    test_shifted_pct       numeric,
    test_change_pp         numeric,
    ci_low_pp              numeric,
    ci_high_pp             numeric,
    wilcoxon_p             numeric,
    improved               integer,
    worsened               integer,
    unchanged              integer,
    shift_zero             integer,
    shift_earlier          integer,
    shift_later            integer
);

-- one row per district: averages over its windows (a plain average, each window counts once)
CREATE OR REPLACE VIEW v_sowing_district AS
SELECT state, census_code_2011, MIN(district_name) AS district_name,
       COUNT(*)                                              AS n_windows,
       ROUND(AVG(hist_compat_pct), 1)                        AS hist_compat_pct,
       ROUND(AVG(recent_compat_pct), 1)                      AS recent_compat_pct,
       ROUND(AVG(change_pp), 1)                              AS change_pp,
       COUNT(*) FILTER (WHERE status = 'compatible')         AS n_compatible,
       COUNT(*) FILTER (WHERE status = 'moderate_or_stable') AS n_moderate,
       COUNT(*) FILTER (WHERE status = 'less_suitable')      AS n_less_suitable
FROM sowing_window_compat
GROUP BY state, census_code_2011;
