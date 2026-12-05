"""db/load.py reads the folder written by scoring/p5_karnataka_labels.py (parsing only; no database)."""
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


def test_parse_scored_folder(tmp_path):
    _w(tmp_path / "final_labels.csv", [
        {"item_id": "K001", "label": "INSUFFICIENT", "basis": "single", "n_labellers": "1", "claim_id": "Karnataka/A#p1#r1", "rule_type": "crop_area"},
        {"item_id": "K002", "label": "SUPPORTED", "basis": "single", "n_labellers": "1", "claim_id": "Karnataka/B#p2#r2", "rule_type": "sowing_window"}])
    _w(tmp_path / "system_scores.csv", [
        {"system": "Code rules only", "n_claims": "60", "accuracy": "0.783", "accuracy_ci": "[0.66, 0.88]", "macro_f1": "0.772", "answered": "23",
         "coverage": "0.383", "answered_correct": "20", "answered_only_accuracy": "0.87", "answered_only_ci": "[0.66, 0.97]",
         "wrong_confident": "3", "abstained_but_gold_had_answer": "10"}])
    _w(tmp_path / "scores_by_claim_type.csv", [
        {"rule_type": "crop_area", "system": "Code rules only", "n": "12", "accuracy": "0.667", "answered": "6", "answered_only_accuracy": "0.667"}])
    items, scores, by_type = load.parse_karnataka_labels(tmp_path)
    assert [i[3] for i in items] == ["not_enough_evidence", "supported"]          # upper-case labels from the scorer are normalised
    s = scores[0]
    assert s[1] == "Code rules only" and s[2] == 60 and s[3] == 0.783
    assert (s[4], s[5]) == (0.66, 0.88) and (s[11], s[12]) == (0.66, 0.97)        # both intervals read back
    assert by_type == [("crop_area", "Code rules only", 12, 0.667, 6, 0.667)]


def test_nums():
    assert load._nums("[0.43, 0.67]") == [0.43, 0.67]
    assert load._nums("") == [] and load._nums(None) == []
