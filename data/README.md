# Data (not in git)

Everything here except this file and `district_crosswalk.csv` is ignored by git. Put the team's data as below
(`python scripts/get_data.py --check` tells you what is missing).

| Folder / file | What | Where it comes from |
|---|---|---|
| `p1/` | Person 1's database export: `districts.csv`, `daily_rainfall.csv`, `daily_temperature.csv`, `crop_records.csv`, `annual_climate_indicators.csv`, `rainfall_xagg_grid_cells.csv` | `EL_data_access.zip` (data/ folder) |
| `processed/claims/`, `processed/claims_planted/` | Person 3's claims, real and with planted errors (one `.jsonl` per census code) | P3's `MAINEL_DRIVE_DATA.zip`, `data/processed/` |
| `processed/eval/eval_claims_draft.jsonl` | the 300-claim evaluation set the agents see (no answers) | same |
| `p3_keys/` | P3's answer keys + `eval_set_draft.csv` (with answers). **Scoring only: never give them to the agents or the baseline** | P3's delivery (`p3_keys/` of the 5 Dec zip) |
| `raw/` | IMD rainfall (`imd/`), 2011 district map (`map_2011/`), crop data (`crops/`): input for the Karnataka data build | `MAINEL_DRIVE_DATA.zip` |
| `p2_karnataka/` | Karnataka evidence data for the 29 plans, built from `raw/` | `python scripts/build_karnataka_data.py` |
| `district_crosswalk.csv` | census code <-> plan / crop / 2011-map district names (small, kept in git) | P2 / P3 |
