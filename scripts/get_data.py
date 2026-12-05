"""Put the team's data where the code expects it (data stays out of git).

    python scripts/get_data.py --check                          # what is there, what is missing
    python scripts/get_data.py --extract EL_data_access.zip MAINEL_DRIVE_DATA.zip P3_keys.zip
                                                                # sort the contents of the zips into data/

The zips come from the team Drive (Person 1: EL_data_access, Person 3: MAINEL_DRIVE_DATA and the answer keys).
Files are found by name anywhere inside a zip, so the zip layout does not matter. Nothing is downloaded.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

P1_FILES = ["districts.csv", "daily_rainfall.csv", "daily_temperature.csv", "crop_records.csv",
            "annual_climate_indicators.csv", "rainfall_xagg_grid_cells.csv"]
KEY_FILES = ["eval_set_draft.csv", "final_labels_real.csv", "answer_key_300.csv", "answer_key_real_gold56.csv",
             "answer_key_real_agreed.csv", "answer_key_real_P1.csv", "answer_key_real_P2.csv", "answer_key_planted_100.csv"]
# (what, path relative to data/, test) in the order they are needed
EXPECTED = [("P1 database export", "p1", lambda p: all((p / f).exists() for f in P1_FILES)),
            ("P3 claims (real)", "processed/claims", lambda p: any(p.glob("*.jsonl"))),
            ("P3 claims (planted)", "processed/claims_planted", lambda p: any(p.glob("*.jsonl"))),
            ("evaluation set for the agents", "processed/eval/eval_claims_draft.jsonl", lambda p: p.exists()),
            ("P3 answer keys (scoring only)", "p3_keys", lambda p: all((p / f).exists() for f in KEY_FILES)),
            ("IMD rainfall", "raw/imd", lambda p: p.is_dir() and any(p.iterdir())),
            ("2011 district map", "raw/map_2011", lambda p: (p / "2011_Dist.shp").exists()),
            ("crop data", "raw/crops", lambda p: any(p.glob("*.csv"))),
            ("district crosswalk", "district_crosswalk.csv", lambda p: p.exists()),
            ("Karnataka evidence data (built)", "p2_karnataka", lambda p: (p / "daily_rainfall.csv").exists())]


def check() -> bool:
    ok = True
    for what, rel, test in EXPECTED:
        here = test(DATA / rel)
        ok &= here
        print(f"{'ok     ' if here else 'MISSING'}  data/{rel:<42} {what}")
    return ok


def _copy_dir(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)


def extract(zips: list[str]):
    for z in zips:
        with tempfile.TemporaryDirectory() as tmp:
            print("reading", z)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(tmp)
            tree = Path(tmp)
            for f in tree.rglob("*"):
                if "_cache" in f.parts or "__MACOSX" in f.parts:
                    continue
                if f.is_file() and f.name in P1_FILES and f.parent.name in ("data", "p1"):
                    (DATA / "p1").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, DATA / "p1" / f.name)
                elif f.is_file() and f.name in KEY_FILES:
                    (DATA / "p3_keys").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, DATA / "p3_keys" / f.name)
                elif f.is_file() and f.name == "eval_claims_draft.jsonl":
                    (DATA / "processed/eval").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, DATA / "processed/eval" / f.name)
                elif f.is_dir() and f.name in ("claims", "claims_planted") and any(f.glob("*.jsonl")):
                    _copy_dir(f, DATA / "processed" / f.name)
                    print("  ", f.name, "->", f"data/processed/{f.name}")
                elif f.is_dir() and f.name in ("imd", "map_2011", "crops"):
                    _copy_dir(f, DATA / "raw" / f.name)
                    print("  ", f.name, "->", f"data/raw/{f.name}")
    print()
    check()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--extract", nargs="+", metavar="ZIP")
    a = ap.parse_args(argv)
    if a.extract:
        extract(a.extract)
        return 0
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
