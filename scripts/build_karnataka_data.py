"""Build the Karnataka evidence data (29 plans) with Person 2's pipeline, no LLM.

    python scripts/build_karnataka_data.py [--raw data/raw] [--out data/p2_karnataka]

Reads IMD rainfall, the 2011 district map and the crop data from data/raw, the plan districts from config/stages.yaml
(stage "karnataka"), and writes daily_rainfall.csv, crop_records.csv, district_keys.csv, state_crops_recent.csv.
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agents.build_p2_data import build_by_code  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--out", default=str(ROOT / "data/p2_karnataka"))
    ap.add_argument("--crosswalk", default=str(ROOT / "data/district_crosswalk.csv"))
    a = ap.parse_args(argv)
    codes = yaml.safe_load((ROOT / "config/stages.yaml").read_text(encoding="utf-8"))["karnataka"]
    print(f"{len(codes)} Karnataka plan districts:", codes)
    build_by_code(Path(a.raw), Path(a.out), codes, Path(a.crosswalk))
    print("done:", a.out)


if __name__ == "__main__":
    main()
