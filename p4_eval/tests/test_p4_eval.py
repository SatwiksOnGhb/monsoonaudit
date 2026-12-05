import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from p4_eval import metrics as M
from p4_eval import stats as S
from p4_eval.adapters import convert
from p4_eval.crop_switch import check
from p4_eval.evaluate import main as eval_main
from p4_eval.schemas import normalize_label
from p4_eval.single_llm import parse_reply, run
from p4_eval.split import fingerprint, make_split


def test_normalize_label_variants():
    assert normalize_label("contradicted/plan_figure") == "CONTRADICTED"
    assert normalize_label("not_enough_evidence") == "INSUFFICIENT"
    assert normalize_label("Supported") == "SUPPORTED"
    with pytest.raises(ValueError):
        normalize_label("maybe")


def test_macro_f1_perfect_two_classes_is_one():
    g = ["SUPPORTED", "CONTRADICTED"] * 5
    assert M.macro_f1(g, g) == 1.0  # absent class not averaged in


def test_abstention_summary():
    g = np.array(["SUPPORTED", "CONTRADICTED", "SUPPORTED", "CONTRADICTED"])
    p = np.array(["SUPPORTED", "INSUFFICIENT", "CONTRADICTED", "CONTRADICTED"])
    a = M.abstention_summary(g, p)
    assert a["coverage"] == 0.75 and a["wrong_confident"] == 1 and a["over_abstained"] == 1


def test_zero_errors_upper_bound_rule_of_three():
    lo, hi = M.clopper_pearson(0, 300)
    assert lo == 0.0 and 0.009 < hi < 0.013


def test_kappa():
    a = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"] * 10
    assert M.cohen_kappa(a, a) == 1.0


def test_mcnemar_and_holm():
    g = np.array(["SUPPORTED"] * 40)
    a = g.copy()
    b = g.copy(); b[:15] = "CONTRADICTED"
    r = S.mcnemar_exact(g, a, b)
    assert r["a_right_b_wrong"] == 15 and r["p"] < 0.001
    adj = S.holm({"x": 0.01, "y": 0.04, "z": 0.5})
    assert adj["x"] == pytest.approx(0.03) and adj["y"] == pytest.approx(0.08)


def test_parse_reply_handles_think_and_bad_ids():
    txt = '<think>hmm</think>{"label":"contradicted","reason":"plan_figure","cited_ids":["c1","c9"]}'
    out = parse_reply(txt, {"c1"})
    assert out["label"] == "CONTRADICTED" and out["citations_valid"] == 0
    assert parse_reply("garbage", set())["parse_error"] == 1


def test_single_llm_run_with_fake_client():
    reply = '{"label":"SUPPORTED","reason":null,"cited_ids":["c1"]}'
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **k: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]))))
    claims = pd.DataFrame({"claim_id": ["E1"], "claim_type": ["rainfall"], "claim_text": ["x"]})
    out = run(claims, {"E1": [{"id": "c1", "tool": "t", "output": {"mm": 1}}]}, client, "m", "rules")
    assert out.loc[0, "label"] == "SUPPORTED" and out.loc[0, "citations_valid"] == 1


def test_adapter_reads_agent_labels(tmp_path):
    f = tmp_path / "a.csv"
    pd.DataFrame({"eval_id": ["E001", "E002"],
                  "label": ["contradicted/recent_data", "not_enough_evidence"]}).to_csv(f, index=False)
    out = convert(f, "E4_full")
    assert list(out["label"]) == ["CONTRADICTED", "INSUFFICIENT"]
    assert out.loc[0, "reason"] == "recent_data"


def test_split_is_stratified_and_fingerprinted():
    df = pd.DataFrame({"claim_id": [str(i) for i in range(200)],
                       "claim_type": ["a", "b", "c", "d"] * 50})
    dev, test = make_split(df, 50)
    assert set(dev["claim_type"]) == set("abcd") and len(dev) + len(test) == 200
    assert fingerprint(test["claim_id"]) == fingerprint(list(reversed(test["claim_id"])))


def test_crop_switch_check():
    sw = pd.DataFrame([{"switch_id": 1, "district_code": "1", "normal_crop": "groundnut",
                        "alt_crop": "horsegram", "delay_weeks": 4, "page": 3, "quote": "q"}])
    season = pd.DataFrame({"district_code": ["1"] * 2, "year": [2015, 2016],
                           "onset_date": ["2015-06-10", "2016-06-12"],
                           "cessation_date": ["2015-10-15", "2016-09-01"]})
    dur = pd.DataFrame({"crop": ["horsegram"], "duration_days": [90]})
    area = pd.DataFrame({"district_code": ["1"], "crop": ["horsegram"], "year": [2022], "area_ha": [10]})
    out = check(sw, season, dur, area, {"1": 158})  # normal onset ~7 Jun
    assert out.loc[0, "season_fit_recent"] == 0.5 and bool(out.loc[0, "still_grown"])


def test_end_to_end_cli(tmp_path):
    rng = np.random.default_rng(1)
    labs = np.array(["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"])
    ids = [f"R{i:03d}" for i in range(150)]
    gold = rng.choice(labs, 150)
    human = pd.DataFrame({"claim_id": ids, "claim_type": rng.choice(["rain", "onset", "sowing"], 150),
                          "label_a": gold, "label_b": gold, "final_label": gold})
    rows = []
    for s, noise in [("E1_rules", .1), ("E2_single_llm", .3), ("E3_agents_no_verifier", .35), ("E4_full", .08)]:
        p = np.where(rng.random(150) < noise, rng.choice(labs, 150), gold)
        rows += [{"system": s, "claim_id": i, "label": l, "latency_s": 1.0} for i, l in zip(ids, p)]
    planted = pd.DataFrame({"claim_id": [f"P{i}" for i in range(30)], "error_type": ["rain_x1.6"] * 30,
                            "expected_label": ["CONTRADICTED"] * 30})
    rows += [{"system": "E4_full", "claim_id": f"P{i}", "label": "CONTRADICTED" if i else "SUPPORTED",
              "latency_s": 1.0} for i in range(30)]
    pd.DataFrame(rows).to_csv(tmp_path / "preds.csv", index=False)
    human.to_csv(tmp_path / "human.csv", index=False)
    planted.to_csv(tmp_path / "planted.csv", index=False)
    eval_main(["--preds", str(tmp_path / "preds.csv"), "--human", str(tmp_path / "human.csv"),
               "--planted", str(tmp_path / "planted.csv"), "--out", str(tmp_path / "res")])
    summ = pd.read_csv(tmp_path / "res" / "real_claims_summary.csv")
    assert len(summ) == 4 and summ.set_index("system").loc["E4_full", "macro_f1"] > 0.8
    pl = pd.read_csv(tmp_path / "res" / "planted_errors_summary.csv")
    assert pl.iloc[0]["caught"] == 29
    assert json.loads((tmp_path / "res" / "report.json").read_text())["kappa_before_adjudication"] == 1.0


def test_export_agents_rollup_and_evidence(tmp_path):
    from p4_eval.export_agents import export_evidence, export_preds, rollup
    assert rollup(["supported", "contradicted"]) == "CONTRADICTED"
    assert rollup(["supported", "not_enough_evidence"]) == "INSUFFICIENT"
    v = [{"eval_id": "E1", "label": "supported", "evidence": [{"call_id": "c1", "tool": "t", "value": 1}],
          "cited_call_ids": ["c1"], "seconds": 10, "verifier": "passed"},
         {"eval_id": "E1", "label": "contradicted", "reason": "plan_figure",
          "evidence": [{"call_id": "c1", "tool": "t", "value": 2}], "cited_call_ids": ["c2"], "seconds": 5}]
    src = tmp_path / "v.jsonl"
    src.write_text("\n".join(json.dumps(x) for x in v))
    df = export_preds(src, "E4_full", tmp_path / "p.csv")
    r = df.iloc[0]
    assert r["label"] == "CONTRADICTED" and r["latency_s"] == 15 and r["citations_valid"] == 0
    export_evidence(src, tmp_path / "e.jsonl")
    ev = json.loads((tmp_path / "e.jsonl").read_text())["evidence"]
    assert [e["id"] for e in ev] == ["k1_c1", "k2_c1"]
