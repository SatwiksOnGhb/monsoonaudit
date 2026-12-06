"""Sowing Windows: do the plans' Kharif sowing windows still fit the rain? Person 2's results (RQ1 compatibility, RQ2 revised windows).

Every number comes from P2's files, loaded unchanged into the database (db/load.py --p2-windows). Nothing is recomputed here except
plain averages and counts for display. Independent of the selected audit run.
"""
from __future__ import annotations

import datetime as dt_

import altair as alt
import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import ui
from screens.overview import _no_plan_features
from screens.shared import f

STATUS = {"compatible": "Compatible", "moderate_or_stable": "Moderate", "less_suitable": "Less suitable", "insufficient_evidence": "Too few years"}
STATUS_COLOR = {"Compatible": ui.GREEN, "Moderate": ui.AMBER, "Less suitable": ui.RED, "Too few years": "#9AA7AD"}
COMPAT = ["#B24A3F", "#E3AFA6", "#F1E2BF", "#A9CFBF", "#14504B"]
CHANGE = ["#B24A3F", "#E8C1BA", "#F2F4F3", "#A9CFBF", "#14504B"]
METRICS = {
    "recent_compat_pct": {"label": "Fit with the rain, 2011-2025 (%)", "stops": COMPAT, "left": "0% of years", "right": "100% of years",
                          "fmt": lambda v: f"{v:.0f}%"},
    "change_pp": {"label": "Change since 1981-2010 (points)", "stops": CHANGE, "left": "fits worse now", "right": "fits better now",
                  "fmt": lambda v: f"{v:+.1f} points"},
}
HOW = ("For each year: sowing day = the later of monsoon onset and the window's start. The year counts as a fit if that day is inside the "
       "window and no dry spell of 10 days or more (under 2.5 mm a day) follows in the next 30 days. Fit = share of years that count. "
       "<b>Compatible</b>: fits in at least 75% of recent years and did not drop more than 5 points. <b>Less suitable</b>: fits in under 50% "
       "of recent years, or dropped 10 points or more. <b>Moderate</b>: the rest. This is a rainfall check only, not a judgement on yield.")


def doy(d) -> str:
    """Day of year (non-leap year) -> '3 Jun'."""
    if d is None or pd.isna(d):
        return ""
    day = dt_.date(2001, 1, 1) + dt_.timedelta(days=int(d) - 1)
    return f"{day.day} {day.strftime('%b')}"


def district_summary(w: pd.DataFrame) -> pd.DataFrame:
    g = w.groupby("census_code_2011")
    out = pd.DataFrame({
        "district_name": g["district_name"].first(),
        "n_windows": g.size(),
        "hist_compat_pct": g["hist_compat_pct"].mean(),
        "recent_compat_pct": g["recent_compat_pct"].mean(),
        "change_pp": g["change_pp"].mean(),
        "n_compatible": g["status"].apply(lambda s: int((s == "compatible").sum())),
        "n_moderate": g["status"].apply(lambda s: int((s == "moderate_or_stable").sum())),
        "n_less": g["status"].apply(lambda s: int((s == "less_suitable").sum())),
    }).reset_index()
    return out


def window_table(w: pd.DataFrame, with_district: bool) -> pd.DataFrame:
    t = pd.DataFrame({
        "District": w["district_name"],
        "Crop": w["crop_plan"],
        "Window in the plan": [txt if isinstance(txt, str) and txt.strip() else f"{doy(a)} to {doy(b)}"
                               for txt, a, b in zip(w["window_text"], w["start_doy"], w["end_doy"])],
        "As dates": [f"{doy(a)} to {doy(b)}" for a, b in zip(w["start_doy"], w["end_doy"])],
        "Fit 1981-2010 (%)": w["hist_compat_pct"].round(0),
        "Fit 2011-2025 (%)": w["recent_compat_pct"].round(0),
        "Change (points)": w["change_pp"].round(1),
        "Status": w["status"].map(STATUS).fillna(w["status"]),
        "Suggested shift (days)": w["shift_days"],
    })
    return t if with_district else t.drop(columns=["District"])


def build_map(shapes: dict, ds: pd.DataFrame, metric: str, sel_code):
    by_code = ds.set_index("census_code_2011")
    spec = METRICS[metric]
    if metric == "recent_compat_pct":
        lo, hi = 0.0, 100.0
    else:
        v = ds[metric].dropna().astype(float)
        m = max(5.0, float(v.abs().max())) if len(v) else 5.0
        lo, hi = -m, m
    feats = []
    for ft in shapes.get("features", []):
        code = int(ft["properties"]["census_code_2011"])
        row = by_code.loc[code] if code in by_code.index else None
        v = f(row[metric]) if row is not None else None
        fill = ui.scale_color(spec["stops"], (v - lo) / (hi - lo)) if v is not None else ui.NO_DATA
        if row is not None:
            t_w = f"{int(row['n_windows'])} windows"
            t_s = f"{int(row['n_compatible'])} compatible, {int(row['n_moderate'])} moderate, {int(row['n_less'])} less suitable"
            t_p = f"{f(row['hist_compat_pct']):.0f}% → {f(row['recent_compat_pct']):.0f}%"
        else:
            t_w, t_s, t_p = "no windows", "-", "-"
        feats.append({"type": "Feature", "geometry": ft["geometry"],
                      "properties": {"code": code, "name": ft["properties"]["district_name"], "fill": fill, "sel": code == sel_code,
                                     "t_metric": spec["fmt"](v) if v is not None else "no value", "t_w": t_w, "t_s": t_s, "t_p": t_p}})
    for ft in _no_plan_features():  # Bengaluru Urban: no plan, approximate outline (same as the Overview map)
        feats.append({"type": "Feature", "geometry": ft["geometry"],
                      "properties": {"code": None, "name": ft["properties"]["name"], "fill": ft["properties"]["fill"], "sel": False,
                                     "no_plan": True, "t_metric": "no plan", "t_w": "-", "t_s": "-", "t_p": "-"}})
    m = folium.Map(location=[14.8, 76.2], zoom_start=7, tiles=None, scrollWheelZoom=False, attribution_control=False, zoom_control=True)
    m.get_root().header.add_child(folium.Element("<style>.leaflet-container{background:#E8EEEE;font-family:Inter,'Segoe UI',system-ui,sans-serif}"
                                                 ".leaflet-tooltip{border-radius:8px;border:1px solid #D3DBDD;color:#1B2A33}</style>"))
    ui.make_offline(m)
    layer = folium.GeoJson(
        {"type": "FeatureCollection", "features": feats},
        style_function=lambda ft: ({"fillColor": ft["properties"]["fill"], "fillOpacity": 0.9, "color": "#7B8A92", "weight": 1.3, "dashArray": "3 3"}
                                   if ft["properties"].get("no_plan") else
                                   {"fillColor": ft["properties"]["fill"], "fillOpacity": 0.92,
                                    "color": ui.NAVY if ft["properties"]["sel"] else "#FFFFFF", "weight": 3 if ft["properties"]["sel"] else 1.1}),
        highlight_function=lambda ft: {"weight": 2.6, "color": ui.TEAL, "fillOpacity": 1.0},
        tooltip=folium.GeoJsonTooltip(fields=["name", "t_metric", "t_p", "t_w", "t_s"],
                                      aliases=["District", spec["label"], "Fit, old → recent", "Windows", "Status"],
                                      sticky=True, labels=True, style="font-size:12.5px;padding:8px 10px;line-height:1.5"),
    ).add_to(m)
    if feats:
        m.fit_bounds(layer.get_bounds())
    return m


def legend(metric: str):
    spec = METRICS[metric]
    grad = ", ".join(spec["stops"])
    ui.md(f'<div class="ma-legend-map"><div class="ma-ramp" style="background:linear-gradient(90deg,{grad})"></div>'
          f'<div class="ma-ramp-lab"><span>{ui.esc(spec["left"])}</span><span></span><span>{ui.esc(spec["right"])}</span></div>'
          f'<div class="ma-legend" style="margin-top:4px"><span style="--c:{ui.NO_DATA}">No sowing windows</span></div></div>')


def status_chart(ds: pd.DataFrame):
    long = ds.melt(id_vars=["district_name"], value_vars=["n_compatible", "n_moderate", "n_less"], var_name="s", value_name="Windows")
    long["Status"] = long["s"].map({"n_compatible": "Compatible", "n_moderate": "Moderate", "n_less": "Less suitable"})
    order = list(ds.sort_values(["n_less", "n_windows"], ascending=[False, False])["district_name"])
    dom = ["Compatible", "Moderate", "Less suitable"]
    return alt.Chart(long).mark_bar().encode(
        y=alt.Y("district_name:N", title=None, sort=order),
        x=alt.X("Windows:Q", title="Sowing windows", axis=alt.Axis(format="d", tickMinStep=1)),
        color=alt.Color("Status:N", title=None, scale=alt.Scale(domain=dom, range=[STATUS_COLOR[d] for d in dom]), sort=dom),
        order=alt.Order("s:N", sort="ascending"),
        tooltip=[alt.Tooltip("district_name:N", title="District"), "Status:N", "Windows:Q"],
    ).properties(height=ui.plot_h(26 * len(order) + 20))


def _rq2(st_, w: pd.DataFrame):
    rq = st_.sowing_rq2()
    ui.section("Revised windows (RQ2)", "Each window was moved by -14 to +14 days, keeping its length. The best move was chosen using 2011-2020 only, "
                                        "then original and moved windows were compared on 2021-2025, years the choice never saw.")
    if rq is None or rq.empty:
        ui.unavailable("RQ2 summary", "The RQ2 summary table is empty.", "<code>db/load.py --p2-windows</code>")
    else:
        r = rq.iloc[0]
        ci = f"95% CI {f(r['ci_low_pp']):.2f} to {f(r['ci_high_pp']):.2f}" if f(r["ci_low_pp"]) is not None else ""
        ui.cards([
            {"label": "Windows tested", "value": ui.fmt_int(r["n_windows"]), "sub": "All four states (P2's primary set)."},
            {"label": "Chosen on 2011-2020", "value": f"{f(r['train_change_pp']):+.1f} points",
             "sub": f"{f(r['train_orig_pct']):.1f}% → {f(r['train_shifted_pct']):.1f}%. Better almost by construction."},
            {"label": "Unseen years 2021-2025", "value": f"{f(r['test_change_pp']):+.2f} points",
             "sub": f"{f(r['test_orig_pct']):.1f}% → {f(r['test_shifted_pct']):.1f}%. {ci}, Wilcoxon p = {f(r['wilcoxon_p']):.4f}.", "tone": "teal"},
            {"label": "On unseen years", "value": f"{int(r['improved'])} better",
             "sub": f"{int(r['worsened'])} worse, {int(r['unchanged'])} unchanged. {int(r['shift_zero'])} windows kept their dates."},
        ])
        ui.note("Only 5 test years, so treat moved windows as suggestions for an expert to review, not as new advice.", "warn")
    moved = w[w["shift_days"].fillna(0) != 0]
    if len(moved):
        st.caption(f"Karnataka: {len(moved)} of {len(w)} windows would move. Mean change on the unseen years: "
                   f"{moved['test_change_pp'].mean():+.1f} points for those windows.")
        t = pd.DataFrame({
            "District": moved["district_name"], "Crop": moved["crop_plan"],
            "Window now": [f"{doy(a)} to {doy(b)}" for a, b in zip(moved["start_doy"], moved["end_doy"])],
            "Move (days)": moved["shift_days"].astype(int),
            "Suggested window": [f"{doy(a + s)} to {doy(b + s)}" if pd.notna(a) and pd.notna(b) else ""
                                 for a, b, s in zip(moved["start_doy"], moved["end_doy"], moved["shift_days"])],
            "Fit 2021-2025 now (%)": moved["test_orig_pct"].round(0), "Fit 2021-2025 moved (%)": moved["test_shifted_pct"].round(0),
            "Change (points)": moved["test_change_pp"].round(1),
        })
        ui.show_df(t.sort_values("Change (points)", ascending=False))


def render(ctx):
    st_ = ctx.store
    ui.header("Sowing Windows", "Do the plans' sowing windows still fit the rain? Person 2's check of every rainfed Kharif sowing window in "
                                "Karnataka's plans, 1981-2010 against 2011-2025. Separate from the claim audit: it does not depend on the selected run.")
    w = st_.sowing_windows()
    if w is None or w.empty:
        ui.unavailable("sowing-window results", "Person 2's compatibility results are not in the database yet.",
                       "<code>db/load.py --p2-windows &lt;folder&gt;</code> with claim_level_results.csv, rq2_overall_comparison.csv and "
                       "verified_sowing_claims.csv")
        return
    w = w.copy()
    ui.note(HOW)
    n = len(w)
    counts = w["status"].value_counts()
    share = lambda k: ui.fmt_pct(100.0 * counts.get(k, 0) / n, 0) + " of windows"
    ui.cards([
        {"label": "Sowing windows", "value": ui.fmt_int(n), "sub": f"Across {w['census_code_2011'].nunique()} districts."},
        {"label": "Compatible", "value": ui.fmt_int(counts.get("compatible", 0)), "sub": share("compatible"), "tone": "green"},
        {"label": "Moderate", "value": ui.fmt_int(counts.get("moderate_or_stable", 0)), "sub": share("moderate_or_stable"), "tone": "amber"},
        {"label": "Less suitable", "value": ui.fmt_int(counts.get("less_suitable", 0)), "sub": share("less_suitable"), "tone": "red"},
    ])
    low_before = int(((w["status"] == "less_suitable") & (w["hist_compat_pct"] < 50)).sum())
    st.caption(f"Average fit: {w['hist_compat_pct'].mean():.0f}% of years in 1981-2010, {w['recent_compat_pct'].mean():.0f}% in 2011-2025 "
               f"({w['change_pp'].mean():+.1f} points). {low_before} of the {int(counts.get('less_suitable', 0))} less suitable windows already fit "
               "in under half the years before 2010, so most of them were weak from the start rather than made worse by recent rain.")

    ds = district_summary(w)
    opts = {int(c): str(nm) for c, nm in ds.sort_values("district_name")[["census_code_2011", "district_name"]].itertuples(index=False)}
    t1, t2, t3 = st.tabs(["Map and district", "Revised windows (RQ2)", "All windows"])
    with t1:
        left, right = st.columns([3, 2], gap="large")
        with left:
            metric = st.radio("Colour the map by", list(METRICS), format_func=lambda k: METRICS[k]["label"], horizontal=True, key="sw_metric")
            sel = st.session_state.get("sel_code")
            shapes = st_.district_shapes()
            if shapes and shapes.get("features"):
                out = st_folium(build_map(shapes, ds, metric, sel), height=480, width=None, returned_objects=["last_active_drawing"], key="sw_map")
                hit = (out or {}).get("last_active_drawing") or {}
                code = (hit.get("properties") or {}).get("code")
                if code is not None and int(code) in opts and int(code) != sel:
                    st.session_state["sel_code"] = int(code)
                    st.rerun()
                legend(metric)
            else:
                ui.unavailable("district map", "No district outlines in the database.")
        with right:
            code = ui.district_select(opts, key="sw_district")
            row = ds[ds["census_code_2011"] == code].iloc[0]
            ui.cards([
                {"label": "Fit 1981-2010", "value": f"{f(row['hist_compat_pct']):.0f}%", "sub": "Average over the district's windows."},
                {"label": "Fit 2011-2025", "value": f"{f(row['recent_compat_pct']):.0f}%", "sub": f"{f(row['change_pp']):+.1f} points", "tone": "teal"},
            ])
            st.caption(f"{int(row['n_windows'])} windows: {int(row['n_compatible'])} compatible, {int(row['n_moderate'])} moderate, "
                       f"{int(row['n_less'])} less suitable.")
        ui.section(f"Sowing windows in {opts[code]}", "One row per crop window in the plan. Suggested shift is the RQ2 move (0 = keep the dates).")
        ui.show_df(window_table(w[w["census_code_2011"] == code], with_district=False))
        ui.section("Status by district", "Districts with the most less suitable windows first.")
        ui.show_chart(status_chart(ds))
    with t2:
        _rq2(st_, w)
    with t3:
        pick = st.multiselect("Status", list(STATUS.values())[:3], default=list(STATUS.values())[:3], key="sw_status")
        t = window_table(w, with_district=True)
        ui.show_df(t[t["Status"].isin(pick)].sort_values(["Change (points)"]), height=520)
        st.caption("Source: Person 2's rainfall_compatibility and RQ2 results (v2.1, 3 Dec 2026) on Person 3's verified sowing windows.")
