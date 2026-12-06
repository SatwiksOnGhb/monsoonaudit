# MonsoonAudit

Checks the numbers in India's district agriculture contingency plans (ICAR-CRIDA) against 45 years of IMD rainfall and
crop records. A claim like "normal onset of monsoon: 1st week of June" is checked by four LLM agents (Investigator,
Judge, Verifier, Synthesizer on a local `qwen3:14b`) and by plain code rules. Each district gets a freshness score.
Everything is software only. No hardware, no cloud LLM.

Course project (RVCE, 5th semester EL; DBMS, TOC, AIML). Team: P1 data and database, P2 evidence pipeline,
P3 claims and labels, P4 agent system and runs, P5 baselines and validation.

## What is in the repo

| Folder | What |
|---|---|
| `src/agents/` | the four agents, tools, rule checks, runner (`run.py`), prompts (only the frozen versions) |
| `src/p2/` | Person 2's rainfall and crop pipeline (IMD grid -> district series) |
| `p4_eval/` | evaluation runs: 300-claim run (`run_overnight.py`), Karnataka runs (`run_karnataka.py`), single-LLM and rules-only baselines, scoring, statistics |
| `scoring/` | error analysis, Karnataka result tables and charts, and the Karnataka hand-label sheets and their scorer (`make_karnataka_label_sheets.py`, `p5_karnataka_labels.py`) |
| `db/` | PostgreSQL + PostGIS schema, loader, compose file ([db/README.md](db/README.md)) |
| `dashboard/` | Streamlit + Folium dashboard, seven pages: overview map, district explorer, plan audit with evidence, rainfall, crops, sowing windows (Person 2's results), model evaluation ([dashboard/README.md](dashboard/README.md)) |
| `scripts/` | `get_data.py`, `build_karnataka_data.py`, `run_all.py` |
| `config/`, `contracts/` | district lists per stage, model settings, the team-approved decision rules |
| `docs/agent_system.md` | the agent system in detail |
| `data/` | not in git, see [data/README.md](data/README.md) |

## Set up

    python -m venv .venv
    .venv\Scripts\activate            # Windows (Linux/Mac: source .venv/bin/activate)
    pip install -r requirements.txt
    python -m pytest -q tests p4_eval/tests

For real runs also install [Ollama](https://ollama.com) and pull the model once: `ollama pull qwen3:14b`
(needs about 9 GB of free memory). The tests and `--dry-run` need neither Ollama nor a database.

## Run it

Put the data in place first (data is shared on the team Drive, not in git):

    python scripts/get_data.py --extract EL_data_access.zip MAINEL_DRIVE_DATA.zip
    python scripts/get_data.py --check

Then either one command:

    python scripts/run_all.py              # data check, build, agents, score, database, dashboard
    python scripts/run_all.py --dry-run    # same with a fake LLM, to test the chain in minutes
    python scripts/run_all.py --list       # print the commands only

or step by step:

    python scripts/build_karnataka_data.py                 # evidence data for 29 Karnataka plans
    python -m p4_eval.run_karnataka                        # normal, planted-error and no-verifier runs (hours; can be stopped and restarted)
    python scoring/p5_karnataka.py --normal runs/ka_normal --planted runs/ka_planted --noverifier runs/ka_noverifier --out results/karnataka
    python db/load.py --schema --p1 data/p1 --alias data/district_crosswalk.csv --claims data/processed --run ka_normal runs/ka_normal --run ka_planted runs/ka_planted --run ka_noverifier runs/ka_noverifier
    streamlit run dashboard/app.py

The 300-claim evaluation (`python -m p4_eval.run_overnight --onset 30sep`) is described in `p4_eval/RUN_P4.md`.
Phase 3 (does the AI know when it is guessing?): `python -m p4_eval.run_phase3` runs versions A (AI alone), B (AI + grounding check, code rules off) and C (full system) on the 60 hand-labelled Karnataka claims, once at temperature 0 and three repeat tries each (about 5 hours, restartable; `--dry-run` tests the chain in a minute). `python scoring/p5_phase3.py` scores them against the labels (accuracy, confidence curves, stability, McNemar) and `python db/load.py --phase3 <folder>` loads the result into the dashboard's "Phase 3" tab.
The Karnataka answer key is made by hand: `python scoring/make_karnataka_label_sheets.py` builds one offline sheet per labeller (raw data printout, no system verdicts), and `python scoring/p5_karnataka_labels.py` scores the runs against the returned CSVs (accuracy, answered-only accuracy, agreement). The labels and the key stay out of git.
The dashboard reads the database; set `EL_DB_*` as in [db/README.md](db/README.md). To check the database side first, run `python scripts/check_dashboard_queries.py`; pages, number definitions and tests are in [dashboard/README.md](dashboard/README.md).

## How a claim is checked

1. The Investigator calls data tools (rainfall totals, onset date, crop area and so on) and collects evidence.
2. The Judge gives a verdict: supported, contradicted or not enough evidence.
3. The Verifier checks the Judge's verdict against the evidence and the decision rules; a disagreement goes back for another round.
4. Code rules (`src/agents/rule_check.py`) check the same claim with fixed thresholds. A verdict the Verifier keeps disputing ends as not enough evidence; the rule result is stored next to it.
5. The Synthesizer turns the verdicts into the district freshness score:
   `100 * supported / (supported + contradicted)`, shown only when at least 5 claims are decided.

## Honest scope

- Results are from one model (`qwen3:14b`) and one laptop; the 300-claim run used the 30 Sep onset rule.
- "Planted errors" are claims edited on purpose (rainfall figure, onset week, sowing window, crop not grown); catch rate is the share of them the system flags.
- No answer keys are in the repo. The scorers read them from `data/p3_keys/` (300-claim set) or from the label CSVs you pass in (Karnataka sample).
