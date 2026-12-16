"""Overview: the whole state at a glance. Counts, a clickable district map, audit coverage and the run this view is based on."""
from __future__ import annotations

import json
import re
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
    "freshness_score": {"label": "Plan still holds (%)", "stops": FRESH, "left": "0% hold", "right": "100% hold", "fmt": lambda v: f"{v:.0f}%"},
    "contradicted_pct": {"label": "Out of date (%)", "stops": CONTRA, "left": "0%", "right": "", "fmt": lambda v: f"{v:.0f}%"},
    "rainfall_change_pct": {"label": "June-Sep rain change", "stops": RAIN, "left": "drier", "right": "wetter", "fmt": lambda v: f"{v:+.1f}%"},
}
METRIC_HELP = {
    "freshness_score": "Of the plan claims that recent data could settle, the share that still hold. Greener = the plan is still right. "
                       "(Shown only when at least 5 claims could be settled.)",
    "contradicted_pct": "Share of all checked plan claims that 2011-2025 data shows are out of date. Redder = more of the plan needs updating.",
    "rainfall_change_pct": "Average June-September rain in 2011-2025 compared with 1981-2010, from IMD rainfall data. "
                           "Brown = drier now, blue = wetter now.",
}
PLAIN = {"supported": "Still holds", "contradicted": "Out of date", "not_enough_evidence": "Can't tell from data"}
SURE = {"high": "few claims left unsettled", "medium": "some claims left unsettled", "low": "many claims left unsettled"}


NO_PLAN_FILE = Path(__file__).resolve().parents[1] / "assets" / "bengaluru_urban_outline.geojson"
NO_PLAN_NOTE = "Dashed outline: Bengaluru Urban has no plan, so it is not checked (outline approximate)."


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
            t_fresh = f"{fr:.0f}%" if fr is not None else f"too few settled ({d_})"
            t_conf = str(row["confidence"]) if isinstance(row["confidence"], str) else "n/a"
            t_claims = f"{i(row['claims_checked'])} checked"
            t_verd = f"✓ {s_}  ✕ {c_}  ? {n_}"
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
    fields = ["name", "t_metric", "t_verd"]
    aliases = ["District", spec["label"], "Results"]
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
    sh = lambda x: ui.fmt_pct(calc.share(x, tot), 0) + " of all checks" if tot else ""
    ui.cards([
        {"label": "✓ Still holds", "value": ui.fmt_int(s), "sub": sh(s) + ". Recent data agrees with the plan.", "tone": "green"},
        {"label": "✕ Out of date", "value": ui.fmt_int(c), "sub": sh(c) + ". Recent data disagrees with the plan.", "tone": "red"},
        {"label": "? Can't tell from data", "value": ui.fmt_int(n), "sub": sh(n) + ". Mostly the plans' \"if the monsoon is late, sow crop X\" advice: "
                                                                          "crop records cannot show whether that switch helps.", "tone": "amber"},
        # {"label": "Verifier disputed", ...}  (moved out of the Overview: technical, see Model Evaluation)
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


def _render_old(ctx):
    """The previous Overview layout, kept unused so any part can be brought back."""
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


# ====================================================================================================================
# Simplified Overview (Dec 2026): plain words, one headline, one real example, and a district card that follows the map.
# ====================================================================================================================
_TAG = re.compile(r"\s*\[c\d+\](\[c\d+\])*")


def _headline(ctx) -> str:
    info, dt = ctx.info, ctx.dtable
    s, c, n = i(info["supported"]), i(info["contradicted"]), i(info["not_enough_evidence"])
    tot = s + c + n
    if not tot:
        return ""
    run = dt[dt["in_run"]]
    worst = run.dropna(subset=["contradicted_pct"]).sort_values("contradicted_pct", ascending=False).head(1)
    drier = int((dt["rainfall_change_pct"].dropna() < 0).sum())
    rain_n = int(dt["rainfall_change_pct"].notna().sum())
    parts = []
    if len(worst):
        w = worst.iloc[0]
        parts.append(f"Most out of date: <b>{ui.esc(w['district_name'])}</b> ({f(w['contradicted_pct']):.0f}% of its checks).")
    if rain_n:
        parts.append(f"June-September rain is lower than before 2010 in {drier} of {rain_n} districts.")
    return ('<div class="ma-note" style="font-size:15px;line-height:1.55">' + " ".join(parts) + "</div>") if parts else ""


def _in_words(ctx) -> str:
    """Audit coverage as one sentence (replaces the coverage bar and the claim-type table)."""
    cs = ctx.store.claim_status_counts(ctx.run_id)
    if cs.empty:
        return ""
    cs = cs[cs["in_run"]]
    g = lambda k: i(cs.loc[cs["check_status"] == k, "n"].sum())
    nc = g("not_checkable")
    total = i(cs["n"].sum())
    if not total:
        return ""
    return (f'<div class="ma-section-sub">About {calc.share(nc, total):.0f}% of the statements in the plans are general advice '
            f'(such as how to save water in a drought). Data cannot prove that right or wrong, so it is not judged; '
            f'everything else is what we checked.</div>')


def _ramp(colors, left, right, mid="", show_missing=False) -> None:
    """Map legend. Only names the grey 'too few to say' colour where it can occur (the % still holds view)."""
    grad = ", ".join(colors)
    miss = (f'<div class="ma-legend" style="margin-top:4px"><span style="--c:{ui.NO_DATA}">Grey: too few settled claims to give a %</span></div>'
            if show_missing else "")
    ui.md(f'<div class="ma-legend-map"><div class="ma-ramp" style="background:linear-gradient(90deg,{grad})"></div>'
          f'<div class="ma-ramp-lab"><span>{ui.esc(left)}</span><span>{ui.esc(mid)}</span><span>{ui.esc(right)}</span></div>{miss}</div>')


def _bar(stops, pos) -> str:
    """A gauge coloured with the map's own colours, so the card and the map always match."""
    if pos is None:
        return ""
    grad = ", ".join(stops)
    pos = max(0.0, min(100.0, pos))
    return (f'<div class="ma-gauge" style="background:linear-gradient(90deg, {grad})"><b style="left:{pos:.1f}%"></b></div>')


def _district_card(ctx, row, metric) -> str:
    """The big number for the selected district. It follows the option chosen for the map."""
    s, c, n = i(row["supported"]), i(row["contradicted"]), i(row["not_enough_evidence"])
    tot, d = s + c + n, calc.decided(s, c)
    spec = METRICS[metric]
    lo, hi = _scale(metric, ctx.dtable[metric])
    v = f(row[metric])
    tone = "teal"
    if metric == "freshness_score":
        lab = "Plan still holds"
        if v is None:
            val, sub = '<span style="color:#6B7F8C">Too few to say</span>', f"Only {d} claims could be settled by the data; at least {calc.MIN_DECIDED} are needed."
        else:
            val, sub = f"{v:.0f}%", f"{s} of the {d} claims the data could settle still hold."
    elif metric == "contradicted_pct":
        lab, tone = "Out of date", "red"
        val = f"{v:.0f}%" if v is not None else "n/a"
        sub = f"{c} of {tot} checked claims disagree with 2011-2025 data."
    else:
        lab, tone = "June-September rain", "teal"
        rr = ctx.store.rainfall_rule(row["district_name"])
        val = f"{v:+.1f}%" if v is not None else "n/a"
        if not rr.empty and f(rr["old_mean_mm"].iloc[0]) is not None:
            r0 = rr.iloc[0]
            ch = f(r0["change_pct"]) or 0
            word = "about the same" if abs(ch) < 5 else ("drier now" if ch < 0 else "wetter now")
            sub = (f"Average June-Sep rain: {f(r0['old_mean_mm']):.0f} mm in 1981-2010 → {f(r0['recent_mean_mm']):.0f} mm in 2011-2025 "
                   f"({word}).")
        else:
            sub = "No rainfall series for this district."
    pos = None if v is None else 100 * (v - lo) / (hi - lo)
    conf = row["confidence"] if isinstance(row["confidence"], str) else None
    sure = (f'<div class="sub" style="margin-top:6px">How sure: <b>{ui.esc(conf)}</b> ({n} of {tot} unsettled)</div>') if conf and tot and metric != "rainfall_change_pct" else ""
    return (f'<div class="ma-metric t-{tone}"><div class="lab">{ui.esc(lab)}</div><div class="val">{val}</div>'
            f'{_bar(spec["stops"], pos)}<div class="sub">{sub}</div>{sure}</div>')


def _example(ctx, code) -> None:
    """One real out-of-date claim from the district, in plain words: what the plan says and what the data shows."""
    get = getattr(ctx.store, "claims", None)
    cl = get(ctx.run_id, int(code)) if get else None
    if cl is None or cl.empty or "explanation" not in cl:
        return
    bad = cl[(cl["label"] == "contradicted") & cl["explanation"].notna()].copy()
    bad = bad[~bad["explanation"].str.contains("100%", regex=False) & ~bad["statement"].str.contains(r"\bis 0(\.0)? ", regex=True)]
    if bad.empty:
        return
    order = {"rainfall_normal": 0, "monsoon_onset": 1, "crop_area": 2, "sowing_window": 3}
    bad["_o"] = bad["claim_type"].map(order).fillna(9) + (bad["reason"] != "recent_data") * 10
    ex = bad.sort_values(["_o", "page"]).iloc[0]
    why = _TAG.sub("", str(ex["explanation"])).strip()
    ui.md('<div class="ma-card" style="margin-top:10px">'
          '<div class="ma-section-sub" style="margin:0 0 4px;text-transform:uppercase;letter-spacing:.06em;font-size:11px">Example from this plan</div>'
          f'<div style="margin-bottom:6px"><b>The plan says:</b> “{ui.esc(ex["statement"])}”'
          + (f' <span style="color:#6B7F8C">(page {i(ex["page"])})</span>' if f(ex["page"]) is not None else "") + '</div>'
          f'<div style="margin-bottom:6px"><b>The data shows:</b> {ui.esc(why)}</div>'
          f'<div><span class="ma-pill" style="color:{ui.RED};background:{ui.RED_BG}"><i>✕</i>Out of date</span> '
          '→ this line of the plan needs updating.</div></div>')


def render(ctx):
    st_ = ctx.store
    dt = ctx.dtable
    ui.header("Are Karnataka's district plans still current?",
              "Each district has a contingency plan written around 2011. We took the factual claims in those plans "
              "(normal rainfall, main crops, sowing dates) and checked them against what actually happened in 2011-2025.")
    # ui.md(_headline(ctx))   (removed on request)

    extracted_all = i(dt["claims_extracted"].sum())
    ui.cards([
        {"label": "District plans", "value": ui.fmt_int(len(dt)), "sub": "One per district, written around 2011", "tone": "teal"},
        {"label": "Statements in the plans", "value": ui.fmt_int(extracted_all), "sub": "Read automatically from the plan PDFs", "tone": "teal"},
        {"label": "Claims checked", "value": ui.fmt_int(i(ctx.info["claims_checked"])),
         "sub": f'{ui.fmt_int(i(ctx.info["verdicts"]))} checks in all, as one claim can name several crops', "tone": "teal"},
    ])
    _verdict_cards(ctx.info)
    with st.expander("What do Still holds, Out of date and Can't tell mean?"):
        from screens.district import GLOSSARY
        ui.md(GLOSSARY)

    shapes = st_.district_shapes()
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        ui.section("District map", "Click a district to see its details on the right.")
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
            _ramp(spec["stops"], left_lab, right_lab, mid, show_missing=metric == "freshness_score")
            if _no_plan_features():
                ui.md(f'<div class="ma-section-sub">{ui.esc(NO_PLAN_NOTE)}</div>')
        ui.md(_in_words(ctx))
        # _coverage(ctx)   (replaced by the sentence above)

    with right:
        opts = district_options(dt)
        ui.district_select(opts, key="ov_pick", label="Choose a district (or click the map)", container=st)
        code = st.session_state.get("sel_code")
        row = dt[dt["census_code_2011"] == code]
        if row.empty:
            ui.note("Click a district on the map, or choose one above.")
        else:
            row = row.iloc[0]
            ui.md(f'<div class="ma-title" style="font-size:21px;margin:6px 0">{ui.esc(row["district_name"])}</div>')
            if not bool(row["in_run"]):
                ui.note("This district is not in the selected run yet, so it has no results.", "warn")
                if metric == "rainfall_change_pct":
                    ui.md(_district_card(ctx, row, metric))
            else:
                ui.md(_district_card(ctx, row, metric))
                s_, c_, n_ = i(row["supported"]), i(row["contradicted"]), i(row["not_enough_evidence"])
                ui.md('<div style="height:8px"></div>' + ui.stacked_bar([(PLAIN["supported"], s_, ui.GREEN), (PLAIN["contradicted"], c_, ui.RED),
                                                                          (PLAIN["not_enough_evidence"], n_, ui.AMBER)]))
                _example(ctx, row["census_code_2011"])
            st.write("")
            c1, c2 = st.columns(2)
            c1.button("Open District Explorer", on_click=ui.goto, args=("District Explorer", int(row["census_code_2011"])), **ui.STRETCH, key="ov_go_district")
            c2.button("See all its claims", on_click=ui.goto, args=("Plan Audit", int(row["census_code_2011"]), int(row["census_code_2011"])),
                      **ui.STRETCH, key="ov_go_audit")
        # _run_card(ctx)   (technical run details: see Model Evaluation)
    # "Districts at a glance" table removed: the same numbers now show for the selected district above.
