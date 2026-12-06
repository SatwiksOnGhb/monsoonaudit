"""db/load.py reads the folder written by scoring/p5_phase3.py (parsing only; no database)."""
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


def test_parse_phase3_folder(tmp_path):
    _w(tmp_path / "phase3_system_scores.csv", [
        {"system": "B t0: AI + grounding check", "n_claims": "60", "accuracy": "0.5", "accuracy_ci": "[0.37, 0.63]", "macro_f1": "0.4", "answered": "52",
         "coverage": "0.867", "answered_correct": "30", "answered_only_accuracy": "0.577", "answered_only_ci": "[0.43, 0.71]", "wrong_confident": "22",
         "abstained_but_gold_had_answer": "5"}])
    _w(tmp_path / "phase3_confidence_curve.csv", [
        {"version": "B", "tau": "0.67", "answered": "40", "coverage": "0.667", "correct": "27", "answered_only_accuracy": "0.675", "ci": "[0.51, 0.81]",
         "wrong_confident": "13", "answers_at_least_as_many_as_D": "False"},
        {"version": "D", "tau": "", "answered": "48", "coverage": "0.8", "correct": "34", "answered_only_accuracy": "0.708", "ci": "[0.56, 0.83]",
         "wrong_confident": "14", "answers_at_least_as_many_as_D": "True"},
        {"version": "A", "tau": "0.0", "answered": "0", "coverage": "0.0", "correct": "0", "answered_only_accuracy": "", "ci": "", "wrong_confident": "0",
         "answers_at_least_as_many_as_D": "False"}])
    _w(tmp_path / "phase3_stability.csv", [{"version": "B", "claims": "60", "all_3_tries_identical": "41", "t0_equals_all_tries": "38"}])
    _w(tmp_path / "phase3_pairwise_mcnemar.csv", [{"system_1": "B_t0", "system_2": "C_t0", "a_right_b_wrong": "2", "a_wrong_b_right": "9", "p": "0.065"}])
    scores, curve, stability, pairwise = load.parse_phase3(tmp_path)
    s = scores[0]
    assert s[1] == "B t0: AI + grounding check" and s[2] == 60 and (s[4], s[5]) == (0.37, 0.63) and (s[10], s[11]) == (0.43, 0.71) and s[12] == 22
    assert curve[0][1:4] == ("B", 0.67, 40) and (curve[0][7], curve[0][8]) == (0.51, 0.81)
    assert curve[1][2] is None                                                    # D has no tau
    assert curve[2][6] is None and curve[2][7] is None                           # nothing answered: no accuracy, no interval
    assert stability == [("B", 60, 41, 38)]
    assert pairwise == [("B_t0", "C_t0", 2, 9, 0.065)]
