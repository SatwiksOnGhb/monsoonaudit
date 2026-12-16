"""Dashboard smoke tests: all seven pages render with a fake data layer (no database needed).

They check the page code (layout, empty and not-loaded states, text escaping), not the SQL. The SQL is checked by tests/test_sql_syntax.py
and tests/test_dashboard_sql.py, and by running scripts/check_dashboard_queries.py against a loaded database (see dashboard/README.md).
"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("folium")
pytest.importorskip("streamlit_folium")
pytest.importorskip("altair")
from streamlit.testing.v1 import AppTest  # noqa: E402

from .dash_fake import make_store  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
PAGES = ["Overview", "District Explorer", "Plan Audit", "Rainfall Analytics", "Crop Analytics", "Sowing Windows", "Model Evaluation"]


def run_app(monkeypatch, **kw):
    monkeypatch.setitem(sys.modules, "store", make_store(**kw))
    return AppTest.from_file(APP, default_timeout=90).run()


def goto(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, (page, [e.value for e in at.exception])
    return at


@pytest.mark.parametrize("empty_results", [False, True])
@pytest.mark.parametrize("partial", [True, False])
def test_all_pages_render(monkeypatch, empty_results, partial):
    at = run_app(monkeypatch, empty_results=empty_results, partial=partial)
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.radio[0].options == PAGES
    for page in PAGES:
        goto(at, page)
        assert not at.exception, page


def test_overview_numbers_come_from_the_data(monkeypatch):
    at = run_app(monkeypatch)
    text = " ".join(m.value for m in at.markdown)
    assert "District plans" in text and ">3<" in text.replace(" ", "")      # 3 plans in the fake table
    assert "750" in text                                                  # 300 + 250 + 200 claims extracted
    assert "Claims checked" in text and "Still holds" in text and "Out of date" in text   # plain-word result cards
    assert any("2 of 3" in m.value for m in at.markdown)                  # partial run is stated, not hidden


def test_partial_run_warns_only_when_partial(monkeypatch):
    at = run_app(monkeypatch, partial=True)
    assert any("covers 2 of 3" in m.value for m in at.markdown)
    at = run_app(monkeypatch, partial=False)
    assert not any("covers" in m.value and "so far" in m.value for m in at.markdown)


def test_no_runs_stops_with_warning(monkeypatch):
    at = run_app(monkeypatch, no_runs=True)
    assert not at.exception
    assert any("No Karnataka run" in w.value for w in at.warning)
    goto(at, "Model Evaluation")


def test_district_explorer_never_shows_score_without_decided_and_confidence(monkeypatch):
    at = run_app(monkeypatch)
    goto(at, "District Explorer")
    text = " ".join(m.value for m in at.markdown)
    assert "Plan still holds" in text and "How sure" in text           # the % never appears without how sure
    assert "26 of the 32 claims the data could settle" in text           # and is stated with the decided count


def test_unscored_district_says_why(monkeypatch):
    at = run_app(monkeypatch)
    goto(at, "District Explorer")
    at.selectbox(key="de_pick").set_value(556).run()                      # Bagalkot: only 10 decided... fake has freshness None
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Too few to say" in text


def test_district_not_in_run_is_flagged(monkeypatch):
    at = run_app(monkeypatch, partial=True)
    goto(at, "District Explorer")
    at.selectbox(key="de_pick").set_value(557).run()
    assert not at.exception
    assert any("not in the selected run" in m.value for m in at.markdown)


def test_plan_audit_filters_and_escaping(monkeypatch):
    at = run_app(monkeypatch)
    goto(at, "Plan Audit")
    at.radio(key="au_result").set_value("all").run()
    at.checkbox(key="au_unchecked").check().run()
    html = " ".join(m.value for m in at.markdown)
    assert "<script>" not in html and "<b>bold" not in html               # database text is escaped
    at.radio(key="au_result").set_value("contradicted").run()
    assert not at.exception
    at.text_input(key="au_text").set_value("no such text anywhere").run()
    assert not at.exception
    assert any("Nothing matches" in m.value for m in at.markdown)


def test_plan_audit_shows_no_verdict_state(monkeypatch):
    at = run_app(monkeypatch)
    goto(at, "Plan Audit")
    at.selectbox(key="au_pick").set_value(557).run()                      # claims of the district that is not in the run
    at.radio(key="au_result").set_value("all").run()
    at.checkbox(key="au_unchecked").check().run()
    assert not at.exception
    assert any("Not checked" in m.value for m in at.markdown)


def test_model_evaluation_not_loaded_states(monkeypatch):
    at = run_app(monkeypatch, empty_results=True)
    goto(at, "Model Evaluation")
    text = " ".join(m.value for m in at.markdown)
    assert "Not available: four-system comparison" in text
    assert "not loaded" in text


def test_model_evaluation_with_results(monkeypatch):
    at = run_app(monkeypatch)
    goto(at, "Model Evaluation")
    text = " ".join(m.value for m in at.markdown)
    assert "Planted errors caught" in text or any("Planted errors caught" in s.value for s in at.markdown)
    assert any("Macro-F1" in str(df.value.columns.tolist()) or "Macro-F1 (95% CI)" in df.value.columns for df in at.dataframe)


def test_karnataka_accuracy_empty_state(monkeypatch):
    at = run_app(monkeypatch)                                   # no hand labels loaded
    goto(at, "Model Evaluation")
    text = " ".join(m.value for m in at.markdown)
    assert "Not available: Karnataka accuracy" in text
    assert "Karnataka hand labels: not loaded" in text


def test_karnataka_accuracy_with_labels(monkeypatch):
    at = run_app(monkeypatch, labels=True)
    goto(at, "Model Evaluation")
    text = " ".join(m.value for m in at.markdown)
    assert "Not available: Karnataka accuracy" not in text
    assert "Karnataka hand labels: loaded" in text
    assert "one person" in text                                  # single-labeller warning
    assert any("Accuracy (95% CI)" in df.value.columns for df in at.dataframe)


def test_phase3_empty_state(monkeypatch):
    at = run_app(monkeypatch)                                   # phase 3 not loaded
    goto(at, "Model Evaluation")
    text = " ".join(m.value for m in at.markdown)
    assert "Not available: Phase 3 results" in text


def test_phase3_with_results(monkeypatch):
    at = run_app(monkeypatch, phase3=True)
    goto(at, "Model Evaluation")
    text = " ".join(m.value for m in at.markdown)
    assert "Not available: Phase 3 results" not in text
    assert "Wrong and confident, B" in text and "one labeller" in text
    def columns(df):
        try:
            return list(df.value.columns)
        except TypeError:                                                      # other tabs' pivot tables do not round-trip in this pyarrow
            return []
    cols = [columns(df) for df in at.dataframe]
    assert any("Cut: share of tries that agree" in c for c in cols)            # confidence-curve table
    assert any("All 3 tries identical" in c for c in cols)                      # stability table


def test_sowing_windows_loaded(monkeypatch):
    at = run_app(monkeypatch)
    goto(at, "Sowing Windows")
    text = " ".join(m.value for m in at.markdown)
    assert "Not available: sowing-window results" not in text
    assert "Less suitable" in text and ">3<" in text.replace(" ", "")     # 3 of the 4 fake windows are less suitable
    assert "<b>x</b>" not in text                                          # crop names are not rendered as HTML
    assert any("Fit 2011-2025 (%)" in df.value.columns for df in at.dataframe)
    assert any("Suggested window" in df.value.columns for df in at.dataframe)   # RQ2 table of moved windows


def test_sowing_windows_empty_state(monkeypatch):
    at = run_app(monkeypatch, sowing=False)
    goto(at, "Sowing Windows")
    text = " ".join(m.value for m in at.markdown)
    assert "Not available: sowing-window results" in text


def test_sowing_windows_without_runs(monkeypatch):
    at = run_app(monkeypatch, no_runs=True)
    assert not at.exception
