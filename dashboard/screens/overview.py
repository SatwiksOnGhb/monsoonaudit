"""Overview: the whole state at a glance. Counts, a clickable district map, audit coverage and the run this view is based on."""
from __future__ import annotations

import json
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import calc
import ui
from screens.shared import district_options, f, i, score_block

FRESH = ["#F1E2BF", "#A9CFBF", "#3E9186", "#14504B"]
CONTRA = ["#F6EEE9", "#E3AFA6", "#B5483F", "#7A2A24"]
RAIN = ["#B7791F", "#EBD9AE", "#F2F4F3", "#B9D3E0", "#2A6F97"]

METRICS = {
    "freshness_score": {"label": "Freshness", "stops": FRESH, "left": "0 (less fresh)", "right": "100 (more fresh)", "fmt": lambda v: f"{v:.1f}"},
    "contradicted_pct": {"label": "Contradicted verdicts (%)", "stops": CONTRA, "left": "0%", "right": "", "fmt": lambda v: f"{v:.1f}%"},
    "rainfall_change_pct": {"label": "June-Sep rainfall change (%)", "stops": RAIN, "left": "drier", "right": "wetter", "fmt": lambda v: f"{v:+.1f}%"},
}
METRIC_HELP = {
    "freshness_score": "Share of decided verdicts the data supports: supported ÷ (supported + contradicted). Needs at least 5 decided verdicts.",
    "contradicted_pct": "Contradicted verdicts as a share of all verdicts in the district, including not-enough-evidence ones.",
    "rainfall_change_pct": "Mean June-September rainfall 2011-2025 compared with 1981-2010. This comes from rainfall data only, not from the audit.",
}


NO_PLAN_FILE = Path(__file__).resolve().parents[1] / "assets" / "bengaluru_urban_outline.geojson"
NO_PLAN_NOTE = ("Bengaluru Urban (dashed outline) has no ICAR-CRIDA plan, so it is not audited and not counted. "
                "Its outline is approximate: the boundary file has no shape for it, so it is drawn as the gap between its neighbours.")


def _no_plan_features() -> list[dict]:
    """The approximate Bengaluru Urban outline (made by scripts/make_bengaluru_urban_outline.py). Empty if the file is missing."""
    try:
        feats = json.loads(NO_PLAN_FILE.read_text(encoding="utf-8"))["features"]
    except (OSError, ValueError, KeyError):
        return []
    return [{"type": "Feature", "geometry": ft["geometry"],
             "properties": {"code": None, "name": "Bengaluru Urban (no plan, outline approximate)", "fill": "#DCE2E4", "sel": False,
                            "in_run": False, "no_plan": True, "t_metric": "no plan", "t_fresh": "-", "t_conf": "-",
                            "t_claims": "-", "t_verd": "-"}} for ft in feats]


def _scale(metric: str, values: pd.Series):
    """(lo, hi) of the colour scale. Freshness is always 0-100 so colours mean the same in every run."""
    v = values.dropna().astype(float)
    if metric == "freshness_score":
        return 0.0, 100.0
    if metric == "contradicted_pct":
        return 0.0, max(10.0, float(-(-v.max() // 5) * 5) if len(v) else 10.0)
    m = max(5.0, float(v.abs().max())) if len(v) else 5.0
    return -m, m


def _value(row, metric):
    return f(row[metric])


def build_map(shapes: dict, dt: pd.DataFrame, metric: str, sel_code):
    """Folium choropleth with no web tiles (so it also works without a map server). One feature per district outline."""
    by_code = dt.set_index("census_code_2011")
    lo, hi = _scale(metric, dt[metric])
    spec = METRICS[metric]
    feats = []
    for ft in shapes["features"]:
        code = int(ft["properties"]["census_code_2011"])
        row = by_code.loc[code] if code in by_code.index else None
        name = ft["properties"]["district_name"]
        in_run = row is not None and bool(row["in_run"])
        v = _value(row, metric) if row is not None else None
        if v is not None and metric == "freshness_score" and not in_run:
            v = None
        fill = ui.scale_color(spec["stops"], (v - lo) / (hi - lo)) if v is not None else (ui.NO_DATA if in_run else ui.NOT_IN_RUN)
        if in_run:
            s_, c_, n_ = i(row["supported"]), i(row["contradicted"]), i(row["not_enough_evidence"])
            d_ = calc.decided(s_, c_)
            fr = f(row["freshness_score"])
            t_fresh = f"{fr:.1f}" if fr is not None else f"not scored ({d_} decided)"
            t_conf = str(row["confidence"]) if isinstance(row["confidence"], str) else "n/a"
            t_claims = f"{i(row['claims_checked'])} checked, {i(row['verdicts'])} verdicts"
            t_verd = f"✓ {s_}   ✕ {c_}   ? {n_}"
        else:
            t_fresh = t_conf = t_claims = t_verd = "-"
        t_metric = spec["fmt"](v) if v is not None else ("not in this run" if not in_run else "no value")
        feats.append({"type": "Feature", "geometry": ft["geometry"],
                      "properties": {"code": code, "name": name, "fill": fill, "sel": code == sel_code, "in_run": in_run,
                                     "t_metric": t_metric, "t_fresh": t_fresh, "t_conf": t_conf, "t_claims": t_claims, "t_verd": t_verd}})
    feats += _no_plan_features()
    m = folium.Map(location=[14.8, 76.2], zoom_start=7, tiles=None, scrollWheelZoom=False, attribution_control=False, zoom_control=True)
    m.get_root().header.add_child(folium.Element(f"<style>.leaflet-container{{background:#E8EEEE;font-family:Inter,'Segoe UI',system-ui,sans-serif}}"
                                                 f".leaflet-tooltip{{border-radius:8px;border:1px solid #D3DBDD;box-shadow:0 2px 8px rgba(14,43,61,.18);color:#1B2A33}}</style>"))
    ui.make_offline(m)
    fields = ["name", "t_metric", "t_fresh", "t_conf", "t_claims", "t_verd"]
    aliases = ["District", spec["label"], "Freshness", "Confidence", "Claims", "Verdicts"]
    layer = folium.GeoJson(
        {"type": "FeatureCollection", "features": feats},
        style_function=lambda ft: ({"fillColor": ft["properties"]["fill"], "fillOpacity": 0.9, "color": "#7B8A92", "weight": 1.3,
                                    "dashArray": "3 3"} if ft["properties"].get("no_plan") else
                                   {"fillColor": ft["properties"]["fill"], "fillOpacity": 0.92,
                                    "color": ui.NAVY if ft["properties"]["sel"] else "#FFFFFF",
                                    "weight": 3 if ft["properties"]["sel"] else 1.1,
                                    "dashArray": None if ft["properties"]["in_run"] else "4 3"}),
        highlight_function=lambda ft: {"weight": 2.6, "color": ui.TEAL, "fillOpacity": 1.0},
        tooltip=folium.GeoJsonTooltip(fields=fields, aliases=aliases, sticky=True, labels=True,
                                      style="font-size:12.5px;padding:8px 10px;line-height:1.5"),
    ).add_to(m)
    if feats:
        m.fit_bounds(layer.get_bounds())
    return m, lo, hi


def _verdict_cards(info):
    s, c, n = i(info["supported"]), i(info["contradicted"]), i(info["not_enough_evidence"])
    tot = s + c + n
    sh = lambda x: ui.fmt_pct(calc.share(x, tot), 0) + " of verdicts" if tot else ""
    ui.cards([
        {"label": "✓ Supported", "value": ui.fmt_int(s), "sub": sh(s), "tone": "green"},
        {"label": "✕ Contradicted", "value": ui.fmt_int(c), "sub": sh(c), "tone": "red"},
        {"label": "? Not enough evidence", "value": ui.fmt_int(n), "sub": sh(n) + ". Left out of the freshness score.", "tone": "amber"},
        {"label": "Verifier disputed", "value": ui.fmt_int(info["disputed"]), "sub": "Verdicts where the Judge and the code rule check disagreed."},
    ])


def _coverage(ctx):
    st_ = ctx.store
    cs = st_.claim_status_counts(ctx.run_id)
    ui.section("Audit coverage", "Of the claims in the audited districts, how many could be checked at all.")
    if cs.empty:
        ui.unavailable("claim coverage", "No claims are loaded for Karnataka.", "<code>python db/load.py --claims data/processed</code>")
        return
    cs = cs[cs["in_run"]]
    cnt = {k: i(cs.loc[cs["check_status"] == k, "n"].sum()) for k in ("checkable", "nee_by_rule", "not_checkable")}
    other = i(cs.loc[~cs["check_status"].isin(cnt), "n"].sum())
    total = sum(cnt.values()) + other
    if total == 0:
        ui.note("This run has no districts yet, so there is nothing to cover.", "warn")
        return
    sent = cnt["checkable"] + cnt["nee_by_rule"]
    parts = [("Checkable against data", cnt["checkable"], ui.TEAL), ("Not enough evidence by rule", cnt["nee_by_rule"], ui.AMBER),
             ("Not checkable", cnt["not_checkable"], "#B5C0C7")]
    if other:
        parts.append(("Other / unset", other, "#D5DBDD"))
    ui.md('<div class="ma-card">' + ui.stacked_bar(parts) +
          f'<div class="ma-section-sub" style="margin-top:10px">{ui.fmt_pct(calc.share(sent, total), 1)} of {ui.fmt_int(total)} claims were sent to the agents '
          f'(checkable or decided by rule). {ui.fmt_int(info_claims_checked(ctx))} of them have a verdict in this run.</div>'
          '<div class="ma-section-sub" style="margin:4px 0 0"><b>Checkable</b>: a rule can compare the claim with rainfall or crop data. '
          '<b>Not enough evidence by rule</b>: a rule applies, but the data cannot settle it (for example a Rabi or Summer sowing window). '
          '<b>Not checkable</b>: no rule applies to this kind of claim, so it gets no verdict.</div></div>')
    with st.expander("Coverage by claim type"):
        ct = st_.claim_type_coverage(ctx.run_id)
        if ct.empty:
            st.caption("No claims in the audited districts.")
        else:
            ct = ct.rename(columns={"claim_type": "Claim type", "extracted": "Extracted", "checkable": "Checkable", "nee_by_rule": "Not enough evidence by rule",
                                    "not_checkable": "Not checkable", "with_verdict": "With a verdict"})
            ui.show_df(ct)


def info_claims_checked(ctx):
    return i(ctx.info["claims_checked"])


def _run_card(ctx):
    r = ctx.info
    ui.section("Run behind these numbers")
    started = r["started_at"]
    when = "n/a" if started is None or pd.isna(started) else pd.Timestamp(started).strftime("%d %b %Y %H:%M")
    loaded = r["loaded_at"]
    ldd = "n/a" if loaded is None or pd.isna(loaded) else pd.Timestamp(loaded).strftime("%d %b %Y %H:%M")
    ui.kv_card(str(r["name"]), [
        ("System", ui.esc(r["system"])), ("Model", ui.esc(r["model"] or "n/a")),
        ("Verifier", "on" if r["verifier"] else "off"), ("Districts audited", f'{i(r["districts_in_run"])} of {len(ctx.dtable)}'),
        ("Verdicts", ui.fmt_int(r["verdicts"])), ("Mean rounds per verdict", ui.fmt_num(r["mean_rounds"], 2)),
        ("LLM calls", ui.fmt_int(r["llm_calls"])), ("Compute time", ui.fmt_num(r["verdict_hours"], 1, " h")),
        ("Run started", when), ("Loaded into database", ldd)])


def render(ctx):
    st_ = ctx.store
    dt, info = ctx.dtable, ctx.info
    in_run = dt[dt["in_run"]]
    ui.header("Are Karnataka's district plans still current?",
              "Claims taken from each district's contingency plan are checked against recent rainfall and crop data. "
              "Every number below comes from the loaded database and the run selected in the sidebar.")

    extracted_all = i(dt["claims_extracted"].sum())
    extracted_run = i(in_run["claims_extracted"].sum())
    checked = i(info["claims_checked"])
    verdicts = i(info["verdicts"])
    ui.cards([
        {"label": "District plans", "value": ui.fmt_int(len(dt)), "sub": f'{i(info["districts_in_run"])} audited in this run', "tone": "teal"},
        {"label": "Claims extracted", "value": ui.fmt_int(extracted_all), "sub": "Statements taken from the plan PDFs", "tone": "teal"},
        {"label": "Claims checked", "value": ui.fmt_int(checked),
         "sub": (f"{ui.fmt_pct(calc.share(checked, extracted_run), 1)} of the {ui.fmt_int(extracted_run)} claims in audited districts") if extracted_run else "", "tone": "teal"},
        {"label": "Verdicts", "value": ui.fmt_int(verdicts),
         "sub": "One per claim and crop, so this can exceed the claims checked" if verdicts > checked else "One per claim and crop", "tone": "teal"},
    ])
    _verdict_cards(info)

    shapes = st_.district_shapes()
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        ui.section("District map")
        metric = st.radio("Colour districts by", list(METRICS), format_func=lambda k: METRICS[k]["label"], horizontal=True, key="ov_metric",
                          label_visibility="collapsed")
        ui.md(f'<div class="ma-section-sub">{ui.esc(METRIC_HELP[metric])}</div>')
        if not shapes["features"]:
            ui.unavailable("district map", "No district outlines were found in the <code>districts</code> table for Karnataka.",
                           "district geometries loaded with <code>db/load.py --p1</code>")
        else:
            m, lo, hi = build_map(shapes, dt, metric, st.session_state.get("sel_code"))
            out = st_folium(m, height=520, width=None, returned_objects=["last_active_drawing"], key="ov_map")
            clicked = (out or {}).get("last_active_drawing") or {}
            code = (clicked.get("properties") or {}).get("code")
            if code is not None and code != st.session_state.get("ov_last_click"):
                st.session_state["ov_last_click"] = code
                st.session_state["sel_code"] = int(code)
            spec = METRICS[metric]
            mid = ""
            right_lab = spec["right"] or ui.fmt_num(hi, 0, "%")
            if metric == "rainfall_change_pct":
                mid, left_lab, right_lab = "no change", f"{lo:.0f}% (drier)", f"+{hi:.0f}% (wetter)"
            else:
                left_lab = spec["left"]
            ui.ramp(spec["stops"], left_lab, right_lab, mid)
            if _no_plan_features():
                ui.md(f'<div class="ma-section-sub">{ui.esc(NO_PLAN_NOTE)}</div>')
        opts = district_options(dt)
        ui.district_select(opts, key="ov_pick", label="Or choose a district", container=st)
        _coverage(ctx)

    with right:
        code = st.session_state.get("sel_code")
        row = dt[dt["census_code_2011"] == code]
        ui.section("Selected district")
        if row.empty:
            ui.note("Click a district on the map, or choose one below the map.")
        else:
            row = row.iloc[0]
            ui.md(f'<div class="ma-title" style="font-size:21px;margin-bottom:6px">{ui.esc(row["district_name"])}</div>')
            if not bool(row["in_run"]):
                ui.note("This district is not in the selected run yet, so it has no verdicts or freshness score.", "warn")
            else:
                ui.md(score_block(row))
                ui.md('<div style="height:8px"></div>' + ui.verdict_bar(row["supported"], row["contradicted"], row["not_enough_evidence"]))
            st.write("")
            c1, c2 = st.columns(2)
            c1.button("Open District Explorer", on_click=ui.goto, args=("District Explorer", int(row["census_code_2011"])), **ui.STRETCH, key="ov_go_district")
            c2.button("Review its claims", on_click=ui.goto, args=("Plan Audit", int(row["census_code_2011"]), int(row["census_code_2011"])),
                      **ui.STRETCH, key="ov_go_audit")
        _run_card(ctx)

    ui.section("Districts at a glance",
               "Sorted by freshness, lowest first. Districts differ in how many claims their plans contain and how many could be checked, "
               "so compare the decided count and confidence along with the score.")
    if in_run.empty:
        ui.unavailable("district table", "The selected run has no district results yet.", "load the run: <code>python db/load.py --run ka_normal runs/ka_normal</code>")
    else:
        t = in_run.copy()
        t["decided"] = t["supported"].fillna(0) + t["contradicted"].fillna(0)
        t = t.sort_values(["freshness_score", "district_name"], na_position="last")
        t = t[["district_name", "freshness_score", "confidence", "decided", "supported", "contradicted", "not_enough_evidence",
               "claims_checked", "verdicts", "rainfall_change_pct"]]
        t.columns = ["District", "Freshness", "Confidence", "Decided", "Supported", "Contradicted", "Not enough evidence",
                     "Claims checked", "Verdicts", "Rainfall change (%)"]
        fmt = st.column_config.NumberColumn
        ui.show_df(t, height=min(36 * (len(t) + 1) + 4, 520),
                   column_config={"Freshness": fmt(format="%.1f"), "Rainfall change (%)": fmt(format="%+.1f"), "Decided": fmt(format="%d"),
                                  "Supported": fmt(format="%d"), "Contradicted": fmt(format="%d"), "Not enough evidence": fmt(format="%d"),
                                  "Claims checked": fmt(format="%d"), "Verdicts": fmt(format="%d")})
        ui.md('<div class="ma-section-sub">"None" under Freshness = fewer than 5 decided verdicts, so no score is given. '
              'Rainfall change is 2011-2025 against 1981-2010 and does not depend on the audit.</div>')
