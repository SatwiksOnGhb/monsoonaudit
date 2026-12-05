# File formats for P4's evaluation (send these to teammates)

All files are CSV, UTF-8, with a header row. Labels may use any team spelling
(`supported`, `contradicted/plan_figure`, `not_enough_evidence`, ...); they are
normalised automatically. Claim IDs must match across files **exactly** (no
matching by row position).

## `human_labels.csv` (real claims only)
Made from P3's files with `python -m p4_eval.from_p3`. `label_a` / `label_b` are optional.
| column | meaning |
|---|---|
| claim_id | same ID as in the claim set |
| claim_type | rainfall / onset / sowing / crop / delay_advice ... |
| label_a | labeller A's label, **before** discussion |
| label_b | labeller B's label, **before** discussion |
| final_label | label after adjudication |

## From P3 (or the existing planted set): `planted.csv`
| column | meaning |
|---|---|
| claim_id | ID of the planted claim |
| error_type | e.g. rainfall_x1.6, onset_shift_4w, crop_not_grown |
| expected_label | usually CONTRADICTED |
| expected_reason | plan_figure / recent_data (optional) |

## From P2: rule-based labels for E1 `p2_rule_labels.csv`
| column | meaning |
|---|---|
| claim_id | claim ID |
| label | rules-v2 label |
| reason | optional |

## From P1 (extension only)
`season.csv`: district_code, year, onset_date, cessation_date (ISO dates, primary onset definition).

## Produced by P4: `predictions.csv`
| column | required | meaning |
|---|---|---|
| system | yes | E1_rules / E2_single_llm / E3_agents_no_verifier / E4_full |
| claim_id | yes | claim ID |
| label | yes | verdict |
| run_id | no | 0 for the main run; 1-4 for repeated runs |
| reason | no | plan_figure / recent_data |
| cited_ids | no | `c1;c3` |
| citations_valid | no | 1 if every cited ID exists and supports the stated numbers |
| latency_s | no | seconds per claim |
