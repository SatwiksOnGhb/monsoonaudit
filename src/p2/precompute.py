"""P2 Precomputation Module for Pilot Runs and Full Evaluation.

Precomputes evidence tables and baseline statistics for districts:
- Baseline & recent seasonal rainfall normals (1981-2010 vs 2011-2025)
- Baseline & recent monsoon onset medians and shifts
- Deficient rainfall years identification (<= 80% baseline)
- District crop rankings (2020-21 to 2022-23) and area changes from 2010-11
- Deficient vs normal year crop response shares
"""

import argparse
import datetime
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .data_retrieval import resolve_data_dir
from .preprocessing import preprocess_crops, preprocess_district_rainfall
from .tools import (
    apply_correction,
    check_normal_crop,
    check_onset_normal,
    check_rainfall_normal,
    check_recommended_action,
)

logger = logging.getLogger("p2.precompute")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Pilot set = 5 Karnataka districts
PILOT_DISTRICTS = {
    578: {"name": "Chamarajanagar", "plan_district": "Chamarajanagar", "state": "Karnataka"},
    566: {"name": "Chitradurga", "plan_district": "Chitradurga", "state": "Karnataka"},
    579: {"name": "Gulbarga", "plan_district": "Gulbarga", "state": "Karnataka"},
    568: {"name": "Shimoga", "plan_district": "Shimoga", "state": "Karnataka"},
    571: {"name": "Tumkur", "plan_district": "Tumkur", "state": "Karnataka"},
}


def run_precomputation(census_codes: Optional[List[int]] = None,
                       data_dir: Optional[Path] = None,
                       out_dir: Optional[Path] = None) -> Dict[str, any]:
    """Run full precomputation pipeline for specified census codes."""
    base = resolve_data_dir(data_dir)
    out_base = Path(out_dir) if out_dir else base / "processed" / "precomputed"
    out_base.mkdir(parents=True, exist_ok=True)

    target_codes = census_codes if census_codes else list(PILOT_DISTRICTS.keys())
    logger.info(f"Starting precomputation for {len(target_codes)} districts...")

    # 1. Ensure clean crops dataset is available
    clean_crops_path = base / "processed" / "clean_crops.csv"
    if clean_crops_path.exists():
        logger.info(f"Loading existing cleaned crops from {clean_crops_path}...")
        crop_df = pd.read_csv(clean_crops_path)
    else:
        logger.info("Cleaned crops not found. Running crop preprocessing...")
        crop_df = preprocess_crops(out_path=clean_crops_path)

    # 2. Ensure district rainfall annual dataset is available
    rain_path = base / "processed" / "district_rainfall_annual.csv"
    need_rain_processing = True
    if rain_path.exists():
        rain_df = pd.read_csv(rain_path)
        existing_codes = set(rain_df["census_code_2011"].unique())
        if "jf_rainfall_mm" in rain_df.columns and all(c in existing_codes for c in target_codes) and len(rain_df[rain_df["census_code_2011"].isin(target_codes)]) >= len(target_codes) * 40:
            need_rain_processing = False
            logger.info(f"Existing rainfall data covers all target districts ({len(rain_df)} rows).")

    if need_rain_processing:
        logger.info(f"Processing rainfall series for target districts {target_codes}...")
        rain_df = preprocess_district_rainfall(census_codes=target_codes, out_path=rain_path)

    # 3. Compute summaries per district
    district_evidence = {}
    rf_rows = []
    crop_rank_rows = []

    for code in target_codes:
        logger.info(f"Precomputing evidence for district {code}...")
        # Rainfall Normal
        rf_eval = check_rainfall_normal(code, rain_df=rain_df)
        rf_eval["census_code"] = code
        rf_rows.append(rf_eval)

        # Onset Normal
        onset_eval = check_onset_normal(code, rain_df=rain_df)
        onset_eval["census_code"] = code

        # District crops summary
        d_crops = crop_df[crop_df["census_code_2011"] == code]
        crop_evals = {}
        if not d_crops.empty:
            unique_crops = sorted(d_crops["standard_crop_name"].dropna().unique())
            for c_name in unique_crops:
                c_eval = check_normal_crop(code, c_name, crop_df=crop_df)
                rec_eval = check_recommended_action(code, c_name, crop_df=crop_df, rain_df=rain_df)
                crop_evals[c_name] = {
                    "normal_crop_check": c_eval,
                    "recommended_action_check": rec_eval
                }
                crop_rank_rows.append({
                    "census_code_2011": code,
                    "crop_name": c_name,
                    "recent_rank": c_eval.get("recent_rank"),
                    "recent_mean_area_ha": c_eval.get("recent_window_mean_area_ha"),
                    "old_mean_area_ha": c_eval.get("old_window_mean_area_ha"),
                    "area_fall_pct": c_eval.get("area_fall_pct"),
                    "normal_crop_label": c_eval.get("label"),
                    "recommended_label": rec_eval.get("label"),
                    "deficient_share_pct": rec_eval.get("deficient_years_area_share_pct"),
                    "normal_share_pct": rec_eval.get("normal_years_area_share_pct"),
                })

        district_evidence[str(code)] = {
            "census_code": code,
            "district_name": PILOT_DISTRICTS.get(code, {}).get("name", str(code)),
            "rainfall_normal": rf_eval,
            "onset_normal": onset_eval,
            "crops": crop_evals
        }

    # 3b. Correct rainfall and onset p-values across districts (the rules use corrected p) and re-label
    apply_correction([d["rainfall_normal"] for d in district_evidence.values()])
    apply_correction([d["onset_normal"] for d in district_evidence.values()])

    # 4. Save precomputed results
    evidence_json_path = out_base / "pilot_evidence.json"
    with open(evidence_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "metadata": {
                "generated_at": datetime.datetime.now().isoformat(),
                "districts_count": len(target_codes),
                "districts": target_codes,
                "data_root": str(base)
            },
            "districts": district_evidence
        }, f, indent=2)
    logger.info(f"District evidence JSON saved to {evidence_json_path}")

    # Save CSV summaries
    rf_csv_path = out_base / "pilot_rainfall_summary.csv"
    pd.DataFrame(rf_rows).to_csv(rf_csv_path, index=False)
    logger.info(f"Rainfall summary saved to {rf_csv_path}")

    crop_csv_path = out_base / "pilot_crop_rankings.csv"
    pd.DataFrame(crop_rank_rows).to_csv(crop_csv_path, index=False)
    logger.info(f"Crop rankings saved to {crop_csv_path}")

    return {
        "status": "success",
        "districts_precomputed": len(target_codes),
        "evidence_json": str(evidence_json_path),
        "rainfall_summary_csv": str(rf_csv_path),
        "crop_rankings_csv": str(crop_csv_path)
    }


def main():
    parser = argparse.ArgumentParser(description="Precompute evidence tables for Monsoon Plan Checker.")
    parser.add_argument("--all", action="store_true", help="Precompute for all districts instead of only pilot")
    parser.add_argument("--codes", nargs="+", type=int, help="Specific census codes to precompute")
    args = parser.parse_args()

    codes = args.codes if args.codes else (None if not args.all else None)
    res = run_precomputation(census_codes=codes)
    print("\n=== Precomputation Summary ===")
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
