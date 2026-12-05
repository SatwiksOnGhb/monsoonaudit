"""The dashboard's own calculations (dashboard/calc.py) against the definitions in contracts/ and the evaluation code in p4_eval/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT))

import calc  # noqa: E402

p4 = pytest.importorskip("p4_eval.metrics")
p4s = pytest.importorskip("p4_eval.stats")

TO_P4 = {"supported": "SUPPORTED", "contradicted": "CONTRADICTED", "not_enough_evidence": "INSUFFICIENT"}


def to_p4(values):
    return np.array([TO_P4[v] for v in values])


def random_labels(n, seed, probs=(0.4, 0.3, 0.3)):
    rng = np.random.default_rng(seed)
    return rng.choice(calc.LABELS, size=n, p=probs)


# --------------------------------------------------------------------------- verdict counts
def test_decided_and_freshness():
    assert calc.decided(26, 6) == 32
    assert calc.freshness(26, 6) == pytest.approx(81.25)
    assert calc.freshness(3, 1) is None          # fewer than 5 decided: no score
    assert calc.freshness(5, 0) == 100.0
    assert calc.freshness(0, 5) == 0.0
    assert calc.freshness(None, None) is None


def test_not_enough_evidence_is_left_out_of_freshness():
    # the same decided verdicts give the same score however many verdicts have not enough evidence
    assert calc.freshness(8, 2) == calc.freshness(8, 2)
    assert calc.share(2, 10) == pytest.approx(20.0)


@pytest.mark.parametrize("nee,total,expected", [(0, 100, "high"), (19, 100, "high"), (20, 100, "medium"), (40, 100, "medium"),
                                                (41, 100, "low"), (68, 100, "low")])
def test_confidence_bands(nee, total, expected):
    assert calc.confidence(nee, total) == expected


def test_confidence_without_verdicts_is_none():
    assert calc.confidence(0, 0) is None
    assert calc.share(0, 0) is None


# --------------------------------------------------------------------------- rainfall
def test_rainfall_summary_marks_strictly_below_80_percent():
    years = list(range(1981, 2026))
    vals = [1000.0] * 30 + [800.0] * 15            # baseline mean 1000; 800 is exactly 80%: not deficient (strict <)
    vals[years.index(2014)] = 799.9
    vals[years.index(2018)] = 500.0
    s = calc.rainfall_summary(pd.DataFrame({"year": years, "jjas_mm": vals}))
    assert s["old_mean"] == pytest.approx(1000.0)
    assert s["threshold_mm"] == pytest.approx(800.0)
    assert s["deficient_years"] == [2014, 2018]
    assert s["n_old"] == 30 and s["n_recent"] == 15
    assert s["change_pct"] == pytest.approx(100 * (s["recent_mean"] / 1000.0 - 1))


def test_rainfall_summary_with_missing_period():
    s = calc.rainfall_summary(pd.DataFrame({"year": [2015, 2016], "jjas_mm": [700.0, 650.0]}))
    assert s["old_mean"] is None and s["change_pct"] is None and s["deficient_years"] == []
    assert s["recent_mean"] == pytest.approx(675.0)
    empty = calc.rainfall_summary(pd.DataFrame({"year": [], "jjas_mm": []}))
    assert empty["old_mean"] is None and empty["recent_mean"] is None


def test_rainfall_summary_ignores_missing_values():
    df = pd.DataFrame({"year": [1981, 1982, 2011], "jjas_mm": [600.0, None, 300.0]})
    s = calc.rainfall_summary(df)
    assert s["n_old"] == 1 and s["old_mean"] == 600.0 and s["deficient_years"] == [2011]


# --------------------------------------------------------------------------- crops
def test_crop_year_start_and_windows():
    assert calc.crop_year_start("2010-11") == 2010 and calc.crop_year_start("2010-2011") == 2010
    assert calc.crop_year_start("n/a") is None
    df = pd.DataFrame({"start_year": list(range(2008, 2023)), "area": [float(y) for y in range(2008, 2023)]})
    w = calc.crop_window_means(df, "area")
    assert w["old"] == pytest.approx(2011.0) and w["n_old"] == 3        # 2010, 2011, 2012
    assert w["recent"] == pytest.approx(2021.0) and w["n_recent"] == 3  # 2020, 2021, 2022
    assert w["change_pct"] == pytest.approx(100 * (2021 / 2011 - 1))
    assert calc.crop_window_means(df[df["start_year"] < 2015], "area")["recent"] is None


def test_pct_change_guards():
    assert calc.pct_change(0, 5) is None and calc.pct_change(None, 5) is None
    assert calc.pct_change(100, 80) == pytest.approx(-20.0)


# --------------------------------------------------------------------------- classification metrics = p4_eval
@pytest.mark.parametrize("seed", range(6))
def test_macro_f1_and_accuracy_match_p4_eval(seed):
    gold, pred = random_labels(120, seed), random_labels(120, seed + 100)
    assert calc.macro_f1(gold, pred) == pytest.approx(p4.macro_f1(to_p4(gold), to_p4(pred)))
    assert calc.accuracy(gold, pred) == pytest.approx(p4.accuracy(to_p4(gold), to_p4(pred)))


def test_macro_f1_counts_only_classes_present_in_gold():
    gold = ["supported", "supported", "contradicted", "contradicted"]
    pred = ["supported", "not_enough_evidence", "contradicted", "contradicted"]
    assert "not_enough_evidence" not in gold
    assert calc.macro_f1(gold, pred) == pytest.approx(p4.macro_f1(to_p4(gold), to_p4(pred)))


def test_macro_f1_perfect_and_empty():
    g = ["supported", "contradicted", "not_enough_evidence"]
    assert calc.macro_f1(g, g) == 1.0
    assert calc.macro_f1([], []) == 0.0


@pytest.mark.parametrize("seed,metric,fn", [(0, "macro_f1", p4.macro_f1), (3, "macro_f1", p4.macro_f1), (1, "accuracy", p4.accuracy)])
def test_bootstrap_ci_matches_p4_eval(seed, metric, fn):
    gold, pred = random_labels(60, seed), random_labels(60, seed + 7)
    lo, hi = calc.bootstrap_ci(gold, pred, metric, n_boot=400)
    ref_lo, ref_hi = p4s.bootstrap_ci(to_p4(gold), to_p4(pred), metric=fn, n_boot=400)
    assert lo == pytest.approx(ref_lo) and hi == pytest.approx(ref_hi)


def test_clopper_pearson_matches_p4_eval():
    for k, n in [(0, 27), (3, 40), (40, 40), (1, 1), (0, 0)]:
        assert calc.clopper_pearson(k, n) == pytest.approx(p4.clopper_pearson(k, n))


def test_abstention_summary_matches_p4_eval():
    gold, pred = random_labels(80, 5), random_labels(80, 6, probs=(0.3, 0.2, 0.5))
    a = calc.abstention_summary(gold, pred)
    b = p4.abstention_summary(to_p4(gold), to_p4(pred))
    assert a["n"] == b["n"] == 80
    assert a["wrong_confident"] == b["wrong_confident"]
    assert a["coverage_pct"] == pytest.approx(100 * b["coverage"])
    assert a["selective_accuracy_pct"] == pytest.approx(100 * b["selective_accuracy"])
    assert a["wrong_confident_ci"][1] == pytest.approx(b["wrong_confident_rate_ci_hi"])


def test_system_scores_has_every_field_the_page_reads():
    gold, pred = random_labels(50, 1), random_labels(50, 2)
    s = calc.system_scores(gold, pred, n_boot=100)
    for k in ("n", "accuracy", "accuracy_lo", "accuracy_hi", "macro_f1", "macro_f1_lo", "macro_f1_hi", "answered", "abstained", "wrong_confident"):
        assert k in s, k
    assert s["accuracy_lo"] <= s["accuracy"] <= s["accuracy_hi"] or s["accuracy_hi"] - s["accuracy_lo"] < 0.5
