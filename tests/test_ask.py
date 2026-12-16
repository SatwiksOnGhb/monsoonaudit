"""The district question box: context building, number check, error handling, and the page with a fake model (no Ollama, no database)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT))

import ask  # noqa: E402
from src.agents.llm_client import FakeLLM  # noqa: E402

CLAIMS = pd.DataFrame({
    "claim_id": ["K/1#p1#r1", "K/1#p2#r2", "K/1#p3#r3"], "claim_type": ["rainfall_normal", "onset_normal", "contingency_crop_change"],
    "statement": ["Normal rainfall is 560 mm", "Sowing starts in week 25", "Switch to sunflower"], "crop_variant": ["", "", "Sunflower"],
    "label": ["supported", "contradicted", "not_enough_evidence"], "page": [4, 6, 9], "verifier": ["passed", "passed", "disputed"]})
RAIN = {"old_mean": 600.4, "recent_mean": 540.2, "change_pct": -10.0, "deficient_years": [2012, 2016]}


def ctx_text():
    return ask.build_context("Belgaum", 555, CLAIMS, {"K/1#p2#r2": "Onset moved 9 days later."}, RAIN)


def test_context_has_counts_rain_and_claim_ids():
    text, ids = ctx_text()
    assert "3 in total; 1 supported (still holds), 1 contradicted (out of date), 1 not enough evidence (can't tell)" in text
    assert "600 mm" in text and "540 mm" in text and "2012, 2016" in text
    assert ids == {"c1": "K/1#p2#r2", "c2": "K/1#p1#r1", "c3": "K/1#p3#r3"}   # out-of-date claims come first
    assert "Onset moved 9 days later." in text


def test_context_without_rain_says_so():
    text, _ = ask.build_context("Belgaum", 555, CLAIMS, {}, None)
    assert "not available" in text


def test_good_answer_passes_number_check():
    text, ids = ctx_text()
    llm = FakeLLM(lambda a, m, t: {"content": "Rainfall fell from 600 mm to 540 mm. Onset moved 9 days later [c1]."})
    r = ask.ask("What changed?", text, llm)
    assert r["error"] is None and r["unmatched"] == []
    assert ask.cited_ids(r["answer"], ids) == ["K/1#p2#r2"]


def test_made_up_number_is_flagged():
    text, _ = ctx_text()
    llm = FakeLLM(lambda a, m, t: {"content": "Rainfall fell by 35% since 2000."})
    r = ask.ask("How much did it fall?", text, llm)
    assert 35.0 in r["unmatched"] and 2000.0 in r["unmatched"]


def test_number_from_the_question_is_allowed():
    text, _ = ctx_text()
    llm = FakeLLM(lambda a, m, t: {"content": "No claim mentions 1990."})
    assert ask.ask("Is there anything about 1990?", text, llm)["unmatched"] == []


def test_prompt_contains_data_and_rules():
    text, _ = ctx_text()
    seen = {}
    def responder(agent, messages, tools):
        seen["m"] = messages
        return {"content": "The audit data does not say."}
    ask.ask("Hello?", text, FakeLLM(responder))
    assert "ONLY" in seen["m"][0]["content"] and "Belgaum" in seen["m"][1]["content"] and "Hello?" in seen["m"][1]["content"]


def test_llm_failure_gives_message_not_crash():
    def boom(agent, messages, tools):
        raise ConnectionError("down")
    r = ask.ask("x?", "data", FakeLLM(boom))
    assert r["answer"] == "" and "Ollama" in r["error"]


def test_empty_question_and_empty_answer():
    assert ask.ask("   ", "data", FakeLLM(lambda a, m, t: {"content": "x"}))["error"]
    assert ask.ask("q?", "data", FakeLLM(lambda a, m, t: {"content": ""}))["error"]


def test_long_question_is_cut():
    seen = {}
    def responder(agent, messages, tools):
        seen["u"] = messages[1]["content"]
        return {"content": "ok"}
    ask.ask("a" * 5000, "data", FakeLLM(responder))
    assert len(seen["u"]) < 400


# ------------------------------------------------------------------ the page
pytest.importorskip("streamlit")
pytest.importorskip("folium")
pytest.importorskip("streamlit_folium")
pytest.importorskip("altair")
from streamlit.testing.v1 import AppTest  # noqa: E402

from .dash_fake import make_store  # noqa: E402

APP = str(ROOT / "dashboard" / "app.py")


def open_district(monkeypatch, content="Belgaum has 6 verdicts [c1]. It said 999 mm."):
    monkeypatch.setitem(sys.modules, "store", make_store())
    monkeypatch.setattr(ask, "get_llm", lambda: FakeLLM(lambda a, m, t: {"content": content}))
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.sidebar.radio[0].set_value("District Explorer").run()
    at.selectbox(key="de_pick").set_value(555).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_page_asks_and_flags_bad_number(monkeypatch):
    at = open_district(monkeypatch)
    at.text_input(key="de_ask_q_555").set_value("How many verdicts?")
    at.button[-1].click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "Belgaum has 6 verdicts" in text
    assert "do not trust" in text and "999" in text           # 999 is not in the data
    assert any("Claims used" in c.value for c in at.caption)


def test_page_shows_error_when_model_is_down(monkeypatch):
    at = open_district(monkeypatch)
    def down():
        raise ConnectionError("nope")
    monkeypatch.setattr(ask, "get_llm", lambda: FakeLLM(lambda a, m, t: down()))
    at.text_input(key="de_ask_q_555").set_value("Anything?")
    at.button[-1].click().run()
    assert not at.exception
    assert any("Ollama" in m.value for m in at.markdown)


def test_page_escapes_html_in_answer(monkeypatch):
    at = open_district(monkeypatch, content="<script>alert(1)</script> done")
    at.text_input(key="de_ask_q_555").set_value("x?")
    at.button[-1].click().run()
    html = " ".join(m.value for m in at.markdown)
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_district_not_in_run_has_no_question_box(monkeypatch):
    monkeypatch.setitem(sys.modules, "store", make_store(partial=True))
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.sidebar.radio[0].set_value("District Explorer").run()
    at.selectbox(key="de_pick").set_value(557).run()
    assert not at.exception
    assert not any(k.startswith("de_ask_q_") for k in [t.key for t in at.text_input])


def test_question_box_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("EL_DISABLE_ASK", "1")
    monkeypatch.setitem(sys.modules, "store", make_store())
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.sidebar.radio[0].set_value("District Explorer").run()
    at.selectbox(key="de_pick").set_value(555).run()
    assert not at.exception
    assert not any(t.key.startswith("de_ask_q_") for t in at.text_input)
