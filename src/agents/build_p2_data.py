"""Build the agents' evidence data from Person 2's pipeline (no LLM).

Rainfall: IMD 0.25 deg gridded daily rain 1981-2025, averaged over each district with Person 2's
method (src/p2/preprocessing.py: IMD cells inside the census 2011 district polygon). Written as one daily
series per district so the 11 agent tools can compute any season, onset or dry spell.
Crops: Person 1's pilot crop export (same source file Person 2 cleans).

    python -m src.agents.build_p2_data --data "../data" --out data/p2_pilot [--codes 578 566 ...]
Then run the agents with AGENT_TOOLS=p2.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import shutil
import sys
from pathlib import Path

import numpy as np

PILOT = [578, 566, 579, 568, 571]


def _p2():
    src = Path(__file__).resolve().parents[1]  # .../src, so `import p2` works
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import scipy.io as sio
    from p2 import preprocessing
    return sio, preprocessing


def district_cells(codes, data: Path):
    """Person 2's grid selection: IMD cells whose centre is inside the census 2011 district polygon."""
    _, pre = _p2()
    shapes = pre.load_census_district_polygons(data / "map_2011" / "2011_Dist.dbf",
                                               data / "map_2011" / "2011_Dist.shp", list(codes))
    return {c: pre.district_grid_cells(shapes[c]) for c in codes}


def state_recent_crops(raw_crops: Path, out: Path, start=2010, end=2022):
    """Crops with positive area anywhere in each state, crop years 2010-11 to 2022-23 (Person 3's window) (rules v2: a crop
    with no data after 2010 in the state is missing data; one the state grows but a district doesn't is not grown there)."""
    import collections
    seen = collections.defaultdict(set)
    with raw_crops.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                y, a = int(str(r["year"])[:4]), float(r["area"])
            except (ValueError, TypeError, KeyError):
                continue
            if start <= y <= end and a > 0:
                seen[(r["state_name"].strip(), r["crop_name"].strip())].add(r["district_name"].strip())
    with (out / "state_crops_recent.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["state", "crop_name", "n_districts"])
        for (s, c), d in sorted(seen.items()):
            w.writerow([s, c, len(d)])
    print(f"state_crops_recent.csv: {len(seen)} state-crop pairs")


def build(data: Path, out: Path, codes, crosswalk: Path, crops: Path, years=range(1981, 2026)):
    sio, pre = _p2()
    names = {}
    with crosswalk.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                names[int(r["census_code_2011"])] = r["crop_district"]
            except (KeyError, ValueError):
                pass
    cells = district_cells(codes, data)
    print({c: f"{v['n_cells']} cells ({v['method']})" for c, v in cells.items()})
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with (out / "daily_rainfall.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["district_name", "census_code_2011", "log_date", "rainfall_mm"])
        for y in years:
            p = data / "imd" / f"RF25_ind{y}_rfp25.nc"
            if not p.exists():
                print(f"missing {p.name}")
                continue
            nc = sio.netcdf_file(p, "r", mmap=False)
            rain = nc.variables["RAINFALL"]
            for c in codes:
                daily = pre.district_daily_series(rain, cells[c])
                d0 = dt.date(y, 1, 1)
                for i, v in enumerate(daily):
                    w.writerow([names[c], c, (d0 + dt.timedelta(days=i)).isoformat(),
                                "" if np.isnan(v) else round(float(v), 2)])
                    n += 1
            nc.close()
            print(y, end=" ", flush=True)
    shutil.copy(crops, out / "crop_records.csv")
    raw = data / "crops" / "crop-wise-area-production-yield.csv"
    if raw.exists():
        state_recent_crops(raw, out)
    print(f"\nwrote {n} daily rows + crop_records.csv to {out}")


def build_by_code(data: Path, out: Path, codes, crosswalk: Path, years=range(1981, 2026)):
    """Like build(), for many districts at once (e.g. the 300-claim eval set). Rows are keyed by census
    code ("C578"), and a 2011 district later split into several crop-data districts gets all their crop
    rows combined. Writes daily_rainfall.csv, crop_records.csv, district_keys.csv, state_crops_recent.csv."""
    import collections
    sio, pre = _p2()
    codes = sorted(set(int(c) for c in codes))
    key = {c: f"C{c}" for c in codes}
    parts, state = collections.defaultdict(set), {}
    with crosswalk.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                c = int(r["census_code_2011"])
            except (KeyError, ValueError):
                continue
            if c in key:
                parts[c].add((r["state"].strip().lower(), r["crop_district"].strip().lower()))
                state[c] = r["state"].strip()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "district_keys.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["census_code_2011", "key", "state", "crop_districts"])
        for c in codes:
            w.writerow([c, key[c], state.get(c, ""), "; ".join(sorted(d for _, d in parts[c]))])
    # crops: every crop-data district that maps to the 2011 district, combined under its key
    owner = {sd: c for c, s in parts.items() for sd in s}
    raw = data / "crops" / "crop-wise-area-production-yield.csv"
    n = 0
    with raw.open(encoding="utf-8-sig") as f, (out / "crop_records.csv").open("w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["district_name", "crop_year", "crop_name", "season", "area"])
        for r in csv.DictReader(f):
            c = owner.get((r["state_name"].strip().lower(), r["district_name"].strip().lower()))
            if c is not None:
                w.writerow([key[c], r["year"], r["crop_name"], r["season"], r["area"]])
                n += 1
    print(f"crop_records.csv: {n} rows; districts with no crop rows: "
          f"{[c for c in codes if not parts.get(c)]}")
    # rainfall: Person 2's polygon method
    shapes = pre.load_census_district_polygons(data / "map_2011" / "2011_Dist.dbf",
                                               data / "map_2011" / "2011_Dist.shp", codes)
    cells = {c: pre.district_grid_cells(shapes[c]) for c in codes if c in shapes}
    rows = 0
    with (out / "daily_rainfall.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["district_name", "census_code_2011", "log_date", "rainfall_mm"])
        for y in years:
            p = data / "imd" / f"RF25_ind{y}_rfp25.nc"
            if not p.exists():
                print(f"missing {p.name}")
                continue
            nc = sio.netcdf_file(p, "r", mmap=False)
            rain = nc.variables["RAINFALL"]
            d0 = dt.date(y, 1, 1)
            for c, cell in cells.items():
                daily = pre.district_daily_series(rain, cell)
                for i, v in enumerate(daily):
                    w.writerow([key[c], c, (d0 + dt.timedelta(days=i)).isoformat(),
                                "" if np.isnan(v) else round(float(v), 2)])
                    rows += 1
            nc.close()
    print(f"daily_rainfall.csv: {rows} rows for {len(cells)} districts")
    state_recent_crops(raw, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data", help="folder with imd/ and map_2011/")
    ap.add_argument("--out", default="data/p2_pilot")
    ap.add_argument("--codes", nargs="*", type=int, default=PILOT)
    ap.add_argument("--crosswalk", default="data/district_crosswalk.csv")
    ap.add_argument("--crops", default="data/person1_pilot/crop_records.csv")
    ap.add_argument("--eval-file", help="build for every district in this claims file (keyed by census code)")
    a = ap.parse_args()
    if a.eval_file:
        import json
        with open(a.eval_file, encoding="utf-8") as f:
            codes = {int(json.loads(l)["census_code_2011"]) for l in f if l.strip()}
        out = Path(a.out if a.out != "data/p2_pilot" else "data/p2_eval")
        build_by_code(Path(a.data), out, codes, Path(a.crosswalk))
    else:
        build(Path(a.data), Path(a.out), a.codes, Path(a.crosswalk), Path(a.crops))
