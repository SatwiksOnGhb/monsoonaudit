-- Phase 3: the AI versions A, B, C (and rules-only D) on P1's hand-labelled Karnataka claims, with repeat tries and confidence curves.
-- Filled by:  python db/load.py --phase3 <folder written by scoring/p5_phase3.py>
-- Empty until the Phase 3 runs have finished and been scored (the dashboard then shows a "not loaded" state).

-- one row per system or try: accuracy against the hand labels (claim level), exact 95% intervals
CREATE TABLE IF NOT EXISTS phase3_score (
    seq                     integer PRIMARY KEY,   -- order the scorer wrote them in
    system                  text NOT NULL UNIQUE,
    n_claims                integer,
    accuracy                numeric,
    accuracy_lo             numeric,
    accuracy_hi             numeric,
    answered                integer,
    coverage                numeric,
    answered_correct        integer,
    answered_only_accuracy  numeric,
    answered_only_lo        numeric,
    answered_only_hi        numeric,
    wrong_confident         integer
);

-- confidence curve: answer only claims the version answers at temperature 0 and where at least `tau` of the 3 tries agree
CREATE TABLE IF NOT EXISTS phase3_curve (
    seq                     integer PRIMARY KEY,
    version                 text NOT NULL,         -- A | B | C | D (D has no tau: one point)
    tau                     numeric,
    answered                integer,
    coverage                numeric,
    correct                 integer,
    answered_only_accuracy  numeric,
    answered_only_lo        numeric,
    answered_only_hi        numeric,
    wrong_confident         integer
);

-- how often the 3 repeat tries gave the same label
CREATE TABLE IF NOT EXISTS phase3_stability (
    version                 text PRIMARY KEY,
    claims                  integer,
    all_3_tries_identical   integer,
    t0_equals_all_tries     integer
);

-- exact McNemar between the temperature-0 answers of two versions
CREATE TABLE IF NOT EXISTS phase3_pairwise (
    system_1         text NOT NULL,
    system_2         text NOT NULL,
    a_right_b_wrong  integer,
    a_wrong_b_right  integer,
    p                numeric,
    PRIMARY KEY (system_1, system_2)
);
