# Database (PostgreSQL + PostGIS)

Stores Person 1's climate data, Person 3's claims, and every agent run, so the dashboard and the evaluation read from
one place. The schema is plain SQL in `schema/` and runs in order (00 to 05).

## Set up

1. Get PostgreSQL 15+ with PostGIS. Easiest: Docker Desktop, then in PowerShell, in the repo root:

       $env:EL_DB_PASSWORD="choose-a-password"
       docker compose up -d

   (Without Docker: install PostgreSQL from postgresql.org, then Stack Builder -> Spatial Extensions -> PostGIS,
   and create the database: `CREATE DATABASE "EL";`.)
2. Tell the loader and the dashboard how to connect (no password is stored in the repo):

       $env:EL_DB_HOST="localhost"; $env:EL_DB_PORT="5432"; $env:EL_DB_NAME="EL"; $env:EL_DB_USER="postgres"
       $env:EL_DB_PASSWORD="choose-a-password"

3. Check the loader without a database (parses all files, prints row counts):

       python db/load.py --dry-run --p1 data/p1 --alias data/district_crosswalk.csv --claims data/processed

4. Create the tables and load everything:

       python db/load.py --schema --p1 data/p1 --alias data/district_crosswalk.csv --claims data/processed `
           --run ka_normal runs/ka_normal --run ka_planted runs/ka_planted --run ka_noverifier runs/ka_noverifier

   The loader is safe to run again: rows are upserted by key.

## Schema files

| File | What it makes |
|---|---|
| `00_extensions.sql` | PostGIS |
| `01_base_tables.sql` | P1's 7 tables (districts with geometry, daily rainfall and temperature, crop records, annual indicators, grid cells) |
| `02_district_alias.sql` | `district_alias` + `v_district_code` (Thane and Palghar share census code 517) |
| `03_run_tables.sql` | claims (key: claim id + version), runs, verdicts, evidence, district results, evaluation items and predictions |
| `04_views.sql` | the rule checks in SQL (`v_rainfall_rule`, ...), `v_planted_catch`, `v_verifier_effect`, `v_freshness` |
| `05_functions.sql` | `compare_runs(run_a, run_b)` |
| `06_karnataka_labels.sql` | hand labels on Karnataka claims and how each system scores against them |
| `07_sowing_windows.sql` | Person 2's sowing-window compatibility and RQ2 results |
| `08_phase3.sql` | Phase 3: versions A, B, C, D on the hand-labelled claims, repeat tries, confidence curves (`load.py --phase3`) |

Example: `SELECT * FROM compare_runs('ka_normal', 'ka_noverifier');`
