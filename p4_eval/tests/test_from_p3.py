import json

import pandas as pd
import pytest

from p4_eval.evaluate import main as eval_main
from p4_eval.from_p3 import main as from_p3


def _files(tmp_path):
    es = pd.DataFrame({"eval_id": ["E001", "E002", "E003"], "source": ["real", "real", "planted"],
                       "claim_id": ["src/a", "src/b", "src/c"], "claim_type": ["rain", "onset", "rain"],
                       "error_type": ["", "", "rainfall_x1.6"], "expected_label": ["", "", "contradicted"],
                       "expected_reason": ["", "", "plan_figure"]})
    final = pd.DataFrame({"eval_id": ["E001", "E002"], "claim_id": ["src/a", "src/b"], "claim_type": ["rain", "onset"],
                          "label": ["supported", "not_enough_evidence"], "basis": ["agreed", "single"],
                          "n_labellers": [2, 1]})
    es.to_csv(tmp_path / "es.csv", index=False)
    final.to_csv(tmp_path / "final.csv", index=False)
    return es, final


def test_p3_files_reach_evaluate(tmp_path):
    _files(tmp_path)
    from_p3(["--eval-set", str(tmp_path / "es.csv"), "--final", str(tmp_path / "final.csv"), "--out", str(tmp_path)])
    pd.DataFrame({"system": ["E4_full"] * 3, "claim_id": ["E001", "E002", "E003"],
                  "label": ["supported", "supported", "contradicted"]}).to_csv(tmp_path / "p.csv", index=False)
    eval_main(["--preds", str(tmp_path / "p.csv"), "--human", str(tmp_path / "human_labels.csv"),
               "--planted", str(tmp_path / "planted.csv"), "--out", str(tmp_path / "res")])
    rep = json.loads((tmp_path / "res" / "report.json").read_text())
    assert rep == {"n_real_claims": 2}  # no kappa invented for single labels
    s = pd.read_csv(tmp_path / "res" / "real_claims_summary.csv")
    assert s.loc[0, "accuracy"] == 0.5 and s.loc[0, "n"] == 2  # planted claim not mixed in


@pytest.mark.parametrize("col,val", [("claim_id", "src/zzz"), ("eval_id", "E003")])
def test_wrong_or_planted_claim_is_refused(tmp_path, col, val):
    _, final = _files(tmp_path)
    final.loc[0, col] = val
    final.to_csv(tmp_path / "final.csv", index=False)
    with pytest.raises(ValueError):
        from_p3(["--eval-set", str(tmp_path / "es.csv"), "--final", str(tmp_path / "final.csv"),
                 "--out", str(tmp_path)])
