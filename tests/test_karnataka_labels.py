"""Scorer for the Karnataka hand labels: final labels, roll-up and answered-only accuracy on tiny made-up data."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scoring"))
import p5_karnataka_labels as pk  # noqa: E402


def test_roll_up():
    assert pk.roll_up(["supported", "contradicted"]) == "contradicted"
    assert pk.roll_up(["supported", "supported"]) == "supported"
    assert pk.roll_up(["supported", "not_enough_evidence"]) == "not_enough_evidence"
    assert pk.roll_up([]) == "not_enough_evidence"


def _labels(rows):
    return pd.DataFrame(rows).assign(notes="", ai=lambda d: d.get("ai", False))


def test_final_labels_agree_disagree_adjudicate_and_ai():
    rows = [
        {"item_id": "K1", "labeller": "P1", "label": "SUPPORTED", "ai": False},          # single
        {"item_id": "K2", "labeller": "P1", "label": "SUPPORTED", "ai": False},          # agreed
        {"item_id": "K2", "labeller": "P5", "label": "SUPPORTED", "ai": False},
        {"item_id": "K3", "labeller": "P1", "label": "SUPPORTED", "ai": False},          # disagree, adjudicated
        {"item_id": "K3", "labeller": "P5", "label": "CONTRADICTED", "ai": False},
        {"item_id": "K4", "labeller": "P1", "label": "SUPPORTED", "ai": False},          # disagree, pending
        {"item_id": "K4", "labeller": "P5", "label": "INSUFFICIENT", "ai": False},
        {"item_id": "K5", "labeller": "P1", "label": "CONTRADICTED", "ai": True},        # AI-assisted: ignored
    ]
    adj = pd.DataFrame({"item_id": ["K3"], "label": ["contradicted"]})
    final, overlap, dis = pk.final_labels(_labels(rows), adj)
    got = final.set_index("item_id")
    assert got.loc["K1", "basis"] == "single" and got.loc["K2", "basis"] == "agreed"
    assert got.loc["K3", "label"] == "CONTRADICTED" and got.loc["K3", "basis"] == "adjudicated"
    assert "K4" not in got.index and list(dis["item_id"]) == ["K4"]
    assert "K5" not in got.index and len(overlap) == 3


def test_score_answered_only_accuracy():
    gold = pd.DataFrame({"item_id": ["a", "b", "c", "d"],
                         "label": ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT", "SUPPORTED"]})
    key = pd.DataFrame({"item_id": list("abcd"), "claim_id": ["c1", "c2", "c3", "c4"], "rule_type": ["x"] * 4})
    sysd = {"S": {"c1": "supported", "c2": "supported", "c3": "not_enough_evidence", "c4": "not_enough_evidence"}}
    t = pk.score(gold, sysd, key).iloc[0]
    assert t["n_claims"] == 4 and t["answered"] == 2 and t["answered_correct"] == 1
    assert t["answered_only_accuracy"] == 0.5 and t["wrong_confident"] == 1 and t["accuracy"] == 0.5


def test_claim_labels_reads_verifier_and_planted_file_names(tmp_path):
    d = tmp_path / "karnataka" / "555"
    d.mkdir(parents=True)
    rec = [{"claim_id": "K/D#p1#r1~A", "label": "supported", "verifier": "passed", "rule_checks": [{"rules": "supported"}]},
           {"claim_id": "K/D#p1#r1~B", "label": "contradicted", "verifier": "passed", "rule_checks": [{"rules": "contradicted"}]}]
    (d / "verdicts_agents_noverifier.jsonl").write_text("\n".join(json.dumps(r) for r in rec), encoding="utf-8")
    assert pk.claim_labels(tmp_path)["full"] == {"K/D#p1#r1": "contradicted"}
