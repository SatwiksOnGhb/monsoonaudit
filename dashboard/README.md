# MonsoonAudit dashboard

Streamlit + Folium, Karnataka only. Reads PostgreSQL/PostGIS; every number on screen comes from the database or from a
formula on database rows. A part with no data says so on screen and tells you how to load it.

## Run

    # from the repository root, with the database running and loaded (db/README.md)
    set EL_DB_HOST=localhost          # Windows; on Linux/Mac use export
    set EL_DB_PORT=5432
    set EL_DB_NAME=EL
    set EL_DB_USER=postgres
    set EL_DB_PASSWORD=...
    streamlit run dashboard/app.py

It works offline: the map uses a bundled copy of Leaflet (`assets/`, BSD-2 licence) and draws no background tiles, only the
district shapes. Needs Streamlit 1.35 or newer and Altair 5 (`pip install -r requirements.txt`).

Check the database side first (read-only, takes a few seconds):

    python scripts/check_dashboard_queries.py

It runs every query the dashboard uses and compares totals (verdicts per district against the run summary, stored freshness
and confidence against the formulas, evaluation accuracy against `v_eval_accuracy`). `WARN` lines are worth a look; `FAIL` means a
query did not run.

## Pages

| Page | Question it answers |
|---|---|
| Overview | How many plans, claims and verdicts; the district map (freshness, contradicted share or rainfall change); audit coverage; the run behind the numbers |
| District Explorer | One district: score with its confidence and decided count, rainfall history 1981-2025, its claims and verdicts, draft updates |
| Plan Audit | Every claim with filters; pick one to see the plan page link, the Judge's explanation, the rule check, the Verifier note and the evidence and tool calls |
| Rainfall Analytics | June-September trend, baseline vs recent, rain days and dry spells, all districts |
| Crop Analytics | Area, production and yield of one crop in the two windows the crop rules compare |
| Sowing Windows | Person 2's results: do the plans' Kharif sowing windows still fit the rain (1981-2010 vs 2011-2025), by district and window, and the RQ2 revised windows tested on unseen years. Loaded with `db/load.py --p2-windows <folder>`; shows "not loaded" until then |
| Model Evaluation | The 300-claim evaluation (four systems, key by key, with 95% intervals), the Karnataka planted-error and Verifier checks, hand-label accuracy, the Phase 3 confidence curves (`db/load.py --phase3 <folder>`; "not loaded" until then), run settings |

The selected district (map click or dropdown) is shared by Overview and District Explorer and is the starting district on Rainfall and Crop Analytics.
The buttons on those pages open Plan Audit on the same district.

## How to read the numbers

- **Freshness score** = supported / (supported + contradicted) x 100. It is shown only with at least 5 decided verdicts and
  always next to its confidence and the decided count. Verdicts with not enough evidence are not in the ratio.
- **Confidence** comes from the share of verdicts with not enough evidence: under 20% high, up to 40% medium, above 40% low.
- **Verdicts vs claims:** a claim that names several crops gets one verdict per crop, so verdicts can exceed claims checked.
  Districts are not comparable on claim count.
- **Coverage:** *checkable* (a rule can compare the claim with data), *not enough evidence by rule* (a rule applies but the data
  cannot settle it), *not checkable* (no rule applies). They are three different things.
- **Deficient year:** a 2011-2025 year with June-September rain below 80% of the 1981-2010 mean (strictly below). Rainfall
  comes from `mv_jjas_rainfall`, never the daily table.
- **Planted-error detection is not accuracy.** Planted errors are made to be wrong in a detectable way. The 300-claim evaluation is a
  separate test set and is not the Karnataka run.
- **Draft updates** are unreviewed LLM suggestions. The data has no forecasts, prices or reviewer workflow, and temperature is
  not used.

Queries are cached for 5 minutes (`st.cache_data`). After loading a new run, press `C` in the app or restart it.

## Files

| File | What |
|---|---|
| `app.py` | page router, sidebar, run picker |
| `store.py` | all SQL (read-only, one function per query, no schema change) |
| `calc.py` | pure calculations: freshness, confidence, rainfall summary, crop windows, macro-F1, bootstrap interval. No Streamlit |
| `ui.py` | theme (CSS), cards, pills, charts, offline map helpers |
| `screens/` | one module per page |
| `plan_links.csv` | official ICAR-CRIDA plan PDF link per district |
| `assets/` | bundled Leaflet 1.9.4 |

## Tests

    python -m pytest tests/test_dashboard_smoke.py tests/test_dashboard_calc.py tests/test_dashboard_sql.py

- `test_dashboard_smoke.py` opens every page with Streamlit's `AppTest` on a small made-up data layer (`tests/dash_fake.py`),
  including empty and partial states. The made-up numbers are never shown to users.
- `test_dashboard_calc.py` checks `calc.py` against the contract rules and against `p4_eval` (same macro-F1, same bootstrap interval).
- `test_dashboard_sql.py` parses every query in `store.py` and checks each table, view and `alias.column` against `db/schema`.
  It does not run the queries; `scripts/check_dashboard_queries.py` does that on a real database.
