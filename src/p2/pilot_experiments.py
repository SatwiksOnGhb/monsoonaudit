"""P2 Pilot Experiments and Verification Runner.

Executes end-to-end pilot experiments across the 5 pilot districts:
- Chamarajanagar (578)
- Chitradurga (566)
- Gulbarga / Kalaburagi (579)
- Shimoga / Shivamogga (568)
- Tumkur / Tumakuru (571)

Demonstrates tool execution, decision rule evaluation, and validation reporting.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .crop_mapping import export_validation_csv, validate_crop_dataset
from .data_retrieval import check_data_status, resolve_data_dir
from .precompute import PILOT_DISTRICTS
from .tools import (
    check_normal_crop,
    check_onset_normal,
    check_rainfall_normal,
    check_recommended_action,
    check_sowing_window,
)

logger = logging.getLogger("p2.pilot")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_pilot_experiments() -> Dict[str, any]:
    """Execute the full pilot experimental evaluation."""
    base = resolve_data_dir()
    out_dir = base / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n=======================================================")
    print("      MONSOON PLAN CHECKER — P2 PILOT EXPERIMENTS      ")
    print("=======================================================\n")

    # Step 1: Data Retrieval Status
    print("[1/4] Checking dataset availability and status...")
    status = check_data_status()
    print(f"  * IMD Rainfall: {status['rainfall_present_count']} years verified (1981-2025).")
    print(f"  * Crop Dataset: {status['crop_data']['size_mb']} MB (Found: {status['crop_data']['found']}).")
    print(f"  * District Maps: Shapefile components complete: {status['maps_complete']}.")
    print(f"  * Crosswalk: {status['crosswalk_present']}.")

    # Step 2: Load Preprocessed Datasets
    print("\n[2/4] Loading preprocessed datasets...")
    clean_crops_path = out_dir / "clean_crops.csv"
    rain_path = out_dir / "district_rainfall_annual.csv"

    crop_df = pd.read_csv(clean_crops_path) if clean_crops_path.exists() else pd.DataFrame()
    rain_df = pd.read_csv(rain_path) if rain_path.exists() else pd.DataFrame()

    print(f"  * Clean Crops: {len(crop_df):,} records loaded.")
    print(f"  * Annual District Rainfall: {len(rain_df):,} records loaded.")

    # Step 3: Crop-Name Mapping & Validation Audit
    print("\n[3/4] Validating crop-name mappings for pilot districts...")
    pilot_crop_names = sorted(crop_df[crop_df["census_code_2011"].isin(PILOT_DISTRICTS.keys())]["crop_name"].dropna().unique())
    audit_results = validate_crop_dataset(pilot_crop_names)

    val_csv_path = out_dir / "crop_names_validated.csv"
    export_validation_csv(audit_results["records"], val_csv_path)

    print(f"  * Unique crop names in pilot districts: {audit_results['total_names']}")
    print(f"  * Successfully mapped: {audit_results['matched_crops']}")
    print(f"  * Non-crop / land use entries: {audit_results['non_crops_identified']}")
    print(f"  * Unmatched names: {audit_results['unmatched_count']}")
    print(f"  * Mapping coverage: {audit_results['coverage_percent']}%")
    print(f"  * Validation report saved: {val_csv_path}")

    # Step 4: Pilot Tool Evaluation across 5 Districts
    print("\n[4/4] Executing evidence tools on 5 pilot districts...\n")

    pilot_results = {}
    table_rows = []

    for code, dinfo in PILOT_DISTRICTS.items():
        dname = dinfo["name"]
        print(f"-------------------------------------------------------")
        print(f"District {code}: {dname} ({dinfo['state']})")
        print(f"-------------------------------------------------------")

        # A. Rainfall Normal Tool
        rf = check_rainfall_normal(code, rain_df=rain_df)
        print(f"  [Rainfall Normal]")
        print(f"    1981-2010 Mean : {rf.get('old_mean_mm')} mm")
        print(f"    2011-2025 Mean : {rf.get('recent_mean_mm')} mm")
        print(f"    Change %       : {rf.get('change_pct')}%")
        print(f"    P-value        : {rf.get('p_value')} (Significant: {rf.get('is_significant')})")
        print(f"    Deficient Yrs  : {len(rf.get('deficient_years', []))} years (<= {rf.get('deficient_threshold_mm')} mm)")
        print(f"    -> Label       : {rf.get('label').upper()} ({rf.get('rationale')})")

        # B. Onset Normal Tool
        ons = check_onset_normal(code, rain_df=rain_df)
        print(f"  [Monsoon Onset Normal]")
        print(f"    1981-2010 Median : Day {ons.get('old_median_doy')}")
        print(f"    2011-2025 Median : Day {ons.get('recent_median_doy')}")
        print(f"    Shift (days)     : {ons.get('shift_days')} days")
        print(f"    P-value          : {ons.get('p_value')} (Significant: {ons.get('is_significant')})")
        print(f"    -> Label         : {ons.get('label').upper()} ({ons.get('rationale')})")

        # C. Sowing Window Tool (Testing standard kharif window: June III week to July II week)
        sw = check_sowing_window(code, start_month=6, start_week=3, end_month=7, end_week=2, rain_df=rain_df)
        print(f"  [Sowing Window (June W3 - July W2)]")
        print(f"    Window DOY Range : [{sw.get('window_start_doy')}, {sw.get('window_end_doy')}]")
        print(f"    Recent Onset DOY : {sw.get('recent_median_onset_doy')}")
        print(f"    Days Outside     : {sw.get('days_diff')} days")
        print(f"    -> Label         : {sw.get('label').upper()} ({sw.get('rationale')})")

        # D. Top 3 Normal Crops
        d_crops = crop_df[crop_df["census_code_2011"] == code]
        top_crops = (
            d_crops[d_crops["start_year"].isin([2020, 2021, 2022])]
            .groupby("standard_crop_name")["area"]
            .mean()
            .sort_values(ascending=False)
            .head(3)
            .index.tolist()
        )
        print(f"  [Top Crops Check (normal_crop & recommended_action)]")
        crop_summaries = []
        for c in top_crops:
            nc = check_normal_crop(code, c, crop_df=crop_df)
            rec = check_recommended_action(code, c, crop_df=crop_df, rain_df=rain_df)
            print(f"    * Crop: {c:<18} | Rank: #{nc.get('recent_rank')} | Fall: {nc.get('area_fall_pct'):+.1f}% | "
                  f"normal_crop: {nc.get('label')} | rec_action: {rec.get('label')}")
            crop_summaries.append({"crop": c, "normal_crop": nc, "recommended_action": rec})

        pilot_results[str(code)] = {
            "name": dname,
            "rainfall_normal": rf,
            "onset_normal": ons,
            "sowing_window": sw,
            "crops": crop_summaries
        }

        table_rows.append({
            "Census Code": code,
            "District": dname,
            "Rainfall Change %": f"{rf.get('change_pct'):+.1f}%" if rf.get('change_pct') is not None else "N/A",
            "Rainfall Label": rf.get("label", "N/A"),
            "Onset Shift (days)": f"{ons.get('shift_days'):.1f}" if ons.get('shift_days') is not None else "N/A",
            "Onset Label": ons.get("label", "N/A"),
            "Sowing Window Label": sw.get("label", "N/A"),
            "Top Crop": top_crops[0] if top_crops else "N/A"
        })

    # Step 5: Save Pilot Experiment Outputs
    summary_json_path = out_dir / "pilot_experiment_report.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(pilot_results, f, indent=2)

    summary_df = pd.DataFrame(table_rows)
    print("\n=======================================================")
    print("             PILOT EXPERIMENT SUMMARY TABLE            ")
    print("=======================================================")
    print(summary_df.to_string(index=False))
    print(f"\nFull pilot report saved to: {summary_json_path}")

    return {
        "status": "success",
        "districts_tested": len(PILOT_DISTRICTS),
        "summary_table": summary_df.to_dict(orient="records"),
        "report_json": str(summary_json_path)
    }


if __name__ == "__main__":
    run_pilot_experiments()
