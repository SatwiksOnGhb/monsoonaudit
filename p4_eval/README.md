# p4_eval — RQ3 evaluation for MonsoonAudit (P4)

Standalone package. It does not change the agent code; it reads the agents'
output files and teammates' files and produces every RQ3 table for the paper.

## Install
```
pip install pandas numpy scipy openai pytest
python -m pytest -q        # 12 tests should pass
```

## Steps (in order)
1. **Freeze the split** (dev = prompt tuning only):
   `python -m p4_eval.split eval_claims.csv --dev 50 --out splits/`
   Quote the SHA-256 in `splits/FROZEN.txt` in the paper.
2. **Run the systems on `splits/test.csv`** with the same LLM model for E2–E4:
   - E4: existing runner (full system)
   - E3: existing runner with `--no-rule-check`
   - E2: `python -m p4_eval.single_llm splits/test.csv evidence.jsonl preds_E2.csv --model qwen3:14b`
     (`evidence.jsonl` = the evidence the Investigator gathered per claim, so E2 sees the same data)
   - E1: P2's rules-v2 labels
3. **Convert to one file**:
   ```
   python -m p4_eval.adapters agents outputs_E4/eval_labels_agents.csv E4_full preds_E4.csv
   python -m p4_eval.adapters agents outputs_E3/eval_labels_agents.csv E3_agents_no_verifier preds_E3.csv
   python -m p4_eval.adapters rules  p2_rule_labels.csv E1_rules preds_E1.csv
   python -m p4_eval.adapters merge preds_E1.csv preds_E2.csv preds_E3.csv preds_E4.csv predictions.csv
   ```
4. **Evaluate** (when P5's labels arrive):
   `python -m p4_eval.evaluate --preds predictions.csv --human human_labels.csv --planted planted.csv --out results/`
5. **Fill in `results/errors_to_categorise.csv`** by hand (onset text, data gap, threshold edge, ...).
6. **Optional consistency:** run 50 claims 4 more times with `--run-id 1..4 --temperature 0.7`, merge, re-run step 4.
7. **Extension (only if on track):** `p4_eval.crop_switch.check(...)` with P1's season table.

## Outputs in `results/`
| file | use in paper |
|---|---|
| real_claims_summary.csv | main RQ3 table: macro-F1 + CI, accuracy + CI, coverage, wrong-confident (with upper bound), citation accuracy, latency |
| pairwise_tests.csv | McNemar + Holm, macro-F1 difference + CI; `key_comparison` marks E3 vs E4 |
| per_class_*.csv, confusion_*.csv | per-label results |
| accuracy_by_claim_type.csv | where each system fails |
| planted_errors_summary.csv | planted-error benchmark (separate) |
| consistency.csv | repeated-run stability |
| report.json | Cohen's kappa before adjudication |

## Rules
- Never give the agents the human labels or any answer key.
- A claim missing from a system's predictions stops evaluation with an error (no silent row-position matching).
- Unknown label spellings raise an error; add them to `schemas._LABEL_MAP` explicitly.
