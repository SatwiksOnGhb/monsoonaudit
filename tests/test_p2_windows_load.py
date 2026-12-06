"""db/load.py reads Person 2's sowing-window results (parsing only; no database)."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "db"))
import load  # noqa: E402


def _w(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_parse_p2_folder(tmp_path):
    _w(tmp_path / "claim_level_results.csv", [
        {"claim_id": "Karnataka/Bagalkot#p6#r48", "plan_id": "Karnataka/Bagalkot", "state": "Karnataka", "district_name": "Bagalkot",
         "crop_plan": "Sorghum", "crop_data_name": "Jowar", "hist_eval_years_1981_2010": "30", "hist_joint_compat_pct": "26.67",
         "recent_eval_years_2011_2025": "15", "recent_joint_compat_pct": "33.33", "change_pp": "6.66", "compatibility_status": "less_suitable",
         "selected_shift_days": "10", "duration_days": "28", "train_orig_joint_pct": "30.0", "train_sel_joint_pct": "40.0", "train_imp_pp": "10.0",
         "orig_test_joint_pct": "40.0", "sel_test_joint_pct": "40.0", "test_imp_pp": "0.0"},
        {"claim_id": "X#unmatched", "plan_id": "", "state": "Rajasthan", "district_name": "Pali", "crop_plan": "Bajra", "crop_data_name": "",
         "hist_eval_years_1981_2010": "30", "hist_joint_compat_pct": "50", "recent_eval_years_2011_2025": "15", "recent_joint_compat_pct": "60",
         "change_pp": "10", "compatibility_status": "moderate_or_stable", "selected_shift_days": "0", "duration_days": "20",
         "train_orig_joint_pct": "", "train_sel_joint_pct": "", "train_imp_pp": "", "orig_test_joint_pct": "", "sel_test_joint_pct": "", "test_imp_pp": ""}])
    _w(tmp_path / "verified_sowing_claims.csv", [
        {"claim_id": "Karnataka/Bagalkot#p6#r48", "census_code_2011": "556", "window_text": "3 rd June to 1 st July", "start_doy": "154", "end_doy": "182"}])
    _w(tmp_path / "rq2_overall_comparison.csv", [
        {"analysis_set": "primary_375", "total_claims": "375", "total_candidates": "10875", "selected_shift_0": "178", "selected_shift_neg": "43",
         "selected_shift_pos": "154", "mean_train_orig_joint_pct": "72.35", "mean_train_sel_joint_pct": "79.73", "mean_train_imp_pp": "7.39",
         "mean_test_orig_joint_pct": "82.56", "mean_test_sel_joint_pct": "84.11", "mean_test_imp_pp": "1.55", "ci_95_low_pp": "0.587",
         "ci_95_high_pp": "2.507", "wilcoxon_stat": "464.0", "wilcoxon_p": "0.0016", "claims_improved_test": "41", "claims_worsened_test": "16",
         "claims_unchanged_test": "318"}])
    windows, rq2 = load.parse_p2_windows(tmp_path)
    w = windows[0]
    assert w[0] == "Karnataka/Bagalkot#p6#r48" and w[4] == 556 and w[7] == "3 rd June to 1 st July" and (w[8], w[9]) == (154, 182)
    assert w[11] == 26.67 and w[13] == 33.33 and w[15] == "less_suitable" and w[16] == 10 and w[21] == 0.0
    assert windows[1][4] is None and windows[1][6] is None and windows[1][17] is None   # no P3 match, empty numbers -> NULL
    r = rq2[0]
    assert r[0] == "primary_375" and r[1] == 375 and r[7] == 1.55 and (r[8], r[9]) == (0.587, 2.507) and r[11:14] == (41, 16, 318)
    assert r[14:] == (178, 43, 154)
