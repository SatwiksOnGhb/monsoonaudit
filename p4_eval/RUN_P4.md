# P4 runs (PowerShell, inside person4_agents)

## Check
python -m pytest -q tests p4_eval/tests        # 153 passed, 1 skipped (4 Dec)

## Overnight run: all four systems on the 300 claims (about 8-9 hours)
Easiest: double-click run_overnight_30sep.bat (or run_overnight_31aug.bat) in person4_agents.
Or type the command below.
Start Ollama (qwen3:14b), keep the laptop plugged in and awake.

    python -m p4_eval.run_overnight --onset 30sep    # ONLY after all five vote yes
    python -m p4_eval.run_overnight --onset 31aug    # if the vote fails

- 30sep edits the onset code and decision_rules.md (backups: *.bak_31aug).
- If it stops, run the same command again; it resumes.
- Output in runs/<onset>/: predictions.csv, wrong_numbers.csv, run_info.json
- Add --dry-run to test the chain without the model (edits no code).

## Scoring (after P3 sends final_labels_real.csv)
<key> = P3's eval_set_draft.csv. Keep it outside this folder.

    python -m p4_eval.from_p3 --eval-set <key> --final final_labels_real.csv --out ../p5_scoring
    python -m p4_eval.evaluate --preds runs/30sep/predictions.csv --human ../p5_scoring/human_labels.csv --planted ../p5_scoring/planted.csv --out ../p5_scoring/results

Kappa and AC1 for the paper come from P3's p3.score_labels.

## Cost per plan (district runs, full system only)
    python -m src.agents.cost <district run folder>/llm_log.csv
