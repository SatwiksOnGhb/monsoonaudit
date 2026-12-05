-- Hand labels on real Karnataka claims and how the Karnataka systems score against them.
-- Filled by:  python db/load.py --karnataka-labels <folder written by scoring/p5_karnataka_labels.py>
-- Empty until the labels have been collected and scored (the dashboard then shows a "not loaded" state).

-- one row per hand-labelled claim (the final label: one labeller, two who agreed, or the adjudicated one)
CREATE TABLE IF NOT EXISTS karnataka_label_item (
    item_id      text PRIMARY KEY,
    claim_id     text,
    rule_type    text,
    label        text NOT NULL CHECK (label IN ('supported', 'contradicted', 'not_enough_evidence')),
    basis        text,                         -- single | agreed | adjudicated
    n_labellers  integer
);

-- one row per system: accuracy against those labels (claim level), with exact 95% intervals
CREATE TABLE IF NOT EXISTS karnataka_label_score (
    seq                            integer PRIMARY KEY,   -- order the scorer wrote them in
    system                         text NOT NULL UNIQUE,
    n_claims                       integer,
    accuracy                       numeric,
    accuracy_lo                    numeric,
    accuracy_hi                    numeric,
    macro_f1                       numeric,
    answered                       integer,
    coverage                       numeric,
    answered_correct               integer,
    answered_only_accuracy         numeric,
    answered_only_lo               numeric,
    answered_only_hi               numeric,
    wrong_confident                integer,
    abstained_but_gold_had_answer  integer
);

-- accuracy by claim type (small groups: descriptive only)
CREATE TABLE IF NOT EXISTS karnataka_label_by_type (
    rule_type               text NOT NULL,
    system                  text NOT NULL,
    n                       integer,
    accuracy                numeric,
    answered                integer,
    answered_only_accuracy  numeric,
    PRIMARY KEY (rule_type, system)
);
