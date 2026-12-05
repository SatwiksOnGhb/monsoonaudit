-- compare_runs(a, b): label of every claim in run a and run b, side by side.
--   SELECT * FROM compare_runs(1, 3) WHERE differs;
CREATE OR REPLACE FUNCTION compare_runs(run_a integer, run_b integer)
RETURNS TABLE (claim_id text, crop_variant text, claim_version text, census_code_2011 integer,
               label_a text, label_b text, differs boolean)
LANGUAGE sql STABLE AS $$
    SELECT COALESCE(a.claim_id, b.claim_id),
           COALESCE(a.crop_variant, b.crop_variant),
           COALESCE(a.claim_version, b.claim_version),
           COALESCE(a.census_code_2011, b.census_code_2011),
           a.label,
           b.label,
           a.label IS DISTINCT FROM b.label
    FROM (SELECT * FROM verdict WHERE verdict.run_id = run_a) a
    FULL OUTER JOIN (SELECT * FROM verdict WHERE verdict.run_id = run_b) b
      ON a.claim_id = b.claim_id AND a.crop_variant = b.crop_variant AND a.claim_version = b.claim_version
$$;

-- Verifier effect on Karnataka: normal run (with verifier) vs no-verifier run. Run names: ka_normal, ka_noverifier.
CREATE OR REPLACE VIEW v_verifier_effect AS
SELECT x.claim_id, x.crop_variant, x.census_code_2011,
       x.label_a AS label_with_verifier,
       x.label_b AS label_no_verifier,
       x.differs
FROM compare_runs((SELECT run_id FROM run WHERE name = 'ka_normal'),
                  (SELECT run_id FROM run WHERE name = 'ka_noverifier')) x;
