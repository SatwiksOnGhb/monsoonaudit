# Person 4: Agent system (v12, 11 Nov 2026)

Replaces v6 and earlier. Models: qwen3:8b for testing, qwen3:14b for final runs (Qwen3 thinking is turned off and stripped). Pilot = 5 Karnataka districts (config/stages.yaml).
Default LLM: Ollama on your own laptop (free). config/llm.yaml also has the Groq option.

## Changes in v12 (11 Nov): run on Person 3's 300-claim evaluation set
  python -m src.agents.build_p2_data --eval-file data/processed/eval/eval_claims_draft.jsonl   (once; -> data/p2_eval)
  $env:AGENT_TOOLS="p2"; python -m src.agents.run --eval data/processed/eval/eval_claims_draft.jsonl --out outputs_eval_14b
- data/p2_eval: 94 districts, keyed by census code; a 2011 district later split into several crop-data districts
  gets all their crop rows combined. p-values are corrected across all 94 districts.
- Output: outputs_eval_14b/eval/verdicts_agents.jsonl (one per check; multi-crop advice = one per crop) and
  eval_labels_agents.csv (one label per eval_id: contradicted if any crop is, supported if all are, else NEE).
- --resume works. The answer files (eval_set_draft.csv, planted_answers.csv) are never read.

## Changes in v11 (10 Nov): Person 3's v2 claim files + onset = monsoon arrival
- data/processed/ now holds Person 3's v2 files (claims, claims_planted, eval/eval_claims_draft.jsonl).
  The answer key is NOT copied here (Person 5 only). Old files: data/processed_old_2026-11-09/.
- Monsoon onset = first day from 1 June with 20+ mm over 3 days (arrival, as plans state it). The v1 dry-spell
  test gave late-July onsets in dry districts and found an onset in only 4-11 of 30 years.
- State crop window starts 2010-11 (Person 3's). Scripted dry run: 29/30 planted errors caught, all with the
  right reason (the miss: Chitradurga's real onset is late June, so a planted "1st week of July" is within 14 days).

## Changes in v10 (10 Nov): Person 3's rules v2 details
- Verdicts have "reason" (plan_figure | recent_data, only when contradicted). The Judge outputs it (judge_v6);
  the code rule check sends the claim back if the reason is wrong.
- check_status from Person 3's files: not_checkable claims are dropped; nee_by_rule claims get
  not_enough_evidence with no LLM call.
- Missing crop data judged at state level (data/p2_pilot/state_crops_recent.csv, built by build_p2_data):
  no data after 2010 in the state -> not_enough_evidence; grown in the state but not the district -> contradicted.
- Person 2's checker returns the same labels plus contradiction_reason (40 tests).

## Changes in v9 (10 Nov): decision rules v2
- contracts/decision_rules.md v2 (v1 kept as decision_rules_v1_2026-11-09.md). Decisions taken while waiting for replies:
  plan's own rainfall / rainy-days figure 20%+ (and 10 mm / 2 days) from the 1981-2010 mean -> contradicted;
  plan onset week 14+ days from the 1981-2010 median onset -> contradicted; crops missing from the data ->
  not_enough_evidence; Rabi/Summer sowing windows -> not_enough_evidence; min 10 old / 5 recent years; BH-corrected p.
- Tools: compare_periods now covers every plan season (SW/NE monsoon, winter, summer, annual) for rainfall and rainy days.
- Claim view adds "measure", "plan_value" (rainfall) and plan_onset_start/end_doy (onset).
- Prompts judge_v5, verifier_v4; rule_check v2; Person 2's checker uses the same rules (plan_value=, plan_week=).
- Known issue: the agreed onset definition gives late-July onsets in dry districts, so onset plan checks there
  reflect the definition as much as the plan (5 claims in the pilot).

## Changes in v8 (10 Nov): Person 2's pipeline plugged in (AGENT_TOOLS=p2)
- Person 2's package copied to src/p2/ (their tests: PYTHONPATH=src python -m unittest discover -s ../person2_delivery/gitpr/tests).
- Their tools return final labels, so the agents use their DATA PIPELINE instead:
  python -m src.agents.build_p2_data   -> data/p2_pilot/daily_rainfall.csv (IMD 1981-2025, P2 grid method)
  AGENT_TOOLS=p2 runs the 11 agent tools on that data with P2's crop-name mapper and scipy Mann-Whitney.
  Rainfall means/changes/p-values match P2's precomputed results exactly.
- drought_shift now works (P2's method: crop area share in deficient minus normal years).
- Fixed: onset change now uses the MEDIAN shift (the rule), not the mean.
- Person 2's bugs fixed in src/p2 (and ../person2_delivery/p2_fixed.zip for them): crop Total double count,
  processed/raw duplicates, per-season ranking, Korra/Field bean names, annual/NE/summer rain + rainy days,
  district POLYGON instead of bounding box, BH-corrected p-values, min 5 years. See MESSAGE_TO_PERSON2.md.
- Agent tools now report p_adj corrected across districts (Person 2's correct_pvalues, BH).
- If Person 2's data changes: python -m src.agents.build_p2_data  (rebuilds data/p2_pilot).

## Changes in v7 (9 Nov): code rule check + Judge error log
- New src/agents/rule_check.py: applies contracts/decision_rules.md in plain code to the evidence the
  Investigator gathered. In the Verifier, after the number check: if the Judge's label differs from the
  rule label, the claim is sent back with the right label and the deciding numbers. If they agree, the LLM
  Verifier is skipped (faster). Code skips Rabi/Summer sowing windows, non-mm rainfall metrics and unknown
  types; the LLM Verifier handles those as before.
- Ablation for the paper: --no-rule-check (system agents_norulecheck) = old LLM-only Verifier.
- Team decision pending: crops missing from the crop data (mango, tomato...) follow the written rule
  (not ranked -> contradicted). Change ABSENT_CROP_LABEL in rule_check.py if the team decides otherwise.
- Every verdict now has judge_errors (round, attempt, error, raw reply) and rule_checks
  (per round: Judge label, rule label, reason).
- Score any old run against the rules, no LLM:  python -m src.agents.rule_check outputs_pilot/pilot
- Verdict stamp has rule_check: v1/off, so --resume will not mix old v6 verdicts with new ones.
- judge_v4 prompt: the Judge is given valid_call_ids, and a retry message lists them (fixes citing c1/c2
  on retries, the main cause of invalid Judge output in the 9 Nov run).

## Windows quick start (PowerShell, inside this folder)
  # once:
  #   install Ollama from ollama.com
  #   add a user environment variable OLLAMA_CONTEXT_LENGTH = 8192, then restart Ollama
  ollama pull qwen3:8b      # and qwen3:14b for final runs
  pip install -r requirements.txt
  python -m pytest tests/agents -q                 # expect 123 passed on Windows
  mkdir contracts
  python -m src.agents.run --print-rules > contracts/decision_rules.md
  # first real run: 13 Chamarajanagar claims, stand-in tools
  $env:AGENT_TOOLS="standin"
  python -m src.agents.run --stage pilot --districts 578 --claims-file data/processed/claims_test/578.jsonl
  # results: outputs/pilot/578/verdicts_agents.jsonl  (send to Claude to review)

## Install and test (no API key needed)
pip install -r requirements.txt
python -m pytest tests/agents -q          # 89 tests

## Try it on REAL pilot data now (before Person 2's tools exist)
Uses a TEMPORARY stand-in for Person 2's tools (src/agents/standin_tools.py) built on Person 1's
pilot export (data/person1_pilot/), and 13 hand-written test claims from the Chamarajanagar plan
(data/processed/claims_test/578.jsonl). Not for paper results.

  # no API key (scripted LLM):
  AGENT_TOOLS=standin python -m src.agents.run --stage pilot --districts 578 --claims-file data/processed/claims_test/578.jsonl --fake-llm
  # real LLM (Windows PowerShell: $env:AGENT_TOOLS="standin"; $env:GROQ_API_KEY="...")
  python -m src.agents.run --print-rules > contracts/decision_rules.md
  AGENT_TOOLS=standin python -m src.agents.run --stage pilot --districts 578 --claims-file data/processed/claims_test/578.jsonl

Expected with today's data: rainfall/onset claims = not_enough_evidence (rainfall starts 2016).
When Person 2's src/tools/registry.py arrives: set AGENT_TOOLS=real, run check_merge, delete the stand-in.

## Dry run of a whole district on mock data (no API key)
python -m src.agents.run --stage mock --districts 9001 --claims-file tests/agents/claims_mock.jsonl --fake-llm --out outputs_test

## Before the first real run: decision rules
Real runs refuse to start without team-approved rules. Save the built-in copy and get the team to check it:
python -m src.agents.run --print-rules > contracts/decision_rules.md
(or pass --rules-file PATH). The rules file's hash is saved in every verdict.

## Real run
export GROQ_API_KEY=...                   # or edit config/llm.yaml (any OpenAI-compatible API)
python -m src.agents.run --stage pilot [--resume] [--no-verifier] [--planted] [--districts 577]
Exit code is 1 if any district failed (see outputs/<stage>/failures.csv).

## Merge day
python -m src.agents.check_merge --district 577   # then fix the FIX lines in src/agents/adapters.py

## Files (src/agents/)
adapters.py (only file with teammates' names), contracts.py, mock_tools.py, llm_client.py,
investigator.py, judge.py, verifier.py, pipeline.py (retry loop), synthesizer.py, run.py,
cost.py, check_merge.py, fake_llm.py, numbers.py, prompts.py, prompts/*.md

## Outputs (outputs/<stage>/)
<code>/verdicts_<system>.jsonl  one verdict per claim, saved after every claim
district_results.jsonl          one line per district and system
llm_log.csv                     every LLM call (district, claim, agent, prompt version, tokens, seconds)
failures.csv                    failed districts with the error
Systems: agents, agents_noverifier, agents_planted, agents_noverifier_planted.

## --resume rules
- Skips finished claims; re-runs claims that ended in a run error.
- Refuses to continue if prompts or rules changed since the old verdicts (the district fails with a
  clear message). Re-run that system without --resume.
- District drafts are regenerated on resume.

## Changes in v3 (4 Nov)
- Files are written to a temp file and swapped in, so a crash cannot corrupt outputs.
- --resume refuses to mix verdicts made with different prompts or rules.
- Real runs need a rules file; --print-rules saves the built-in copy for review.
- Exit code 1 if any district fails; warns when failures exceed the 5% limit.
- Claims files are checked for duplicate IDs and missing fields.
- The real OpenAI-compatible client is now tested against the openai package (no network).

## Fixed in v2 (4 Nov)
Synthesizer prompt braces (real LLM drafts were always rejected); p = 0.004 shown as "0";
numpy numbers ignored; half-up rounding; run errors counted as NEE; Verifier ran with no evidence;
--resume skipped unfinished districts.

## Known limits (tell the team)
- Not yet run with a real LLM or teammates' real tools and claims.
- The Verifier's re-run check only means something if Person 2's tool cache can be bypassed.
- The number check ignores sign, so a wrong direction is caught only by the LLM rule check.
- Numbers anywhere in a cited output (years, ranks) are allowed, so a wrong small number that
  happens to appear in that output can slip through.
