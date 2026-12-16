"""Rainfall Analytics: June-September rainfall, baseline against recent years, deficient years, rain days and dry spells."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import calc
import ui
from screens.district import rainfall_chart
from screens.shared import district_options

INDICATORS = {
    "days_2_5mm": "Days with 2.5 mm or more",
    "longest_monsoon_dry_spell": "Longest monsoon dry spell (days)",
}

# Left out of this page: the rainfall series stored for "Bijapur" mixes grid cells of Bijapur (Karnataka) and Bijapur (Chhattisgarh).
# The audit itself used a separate, correct data build for Bijapur.
EXCLUDED = ["Bijapur"]


def _palette(n):
    base = [ui.TEAL, ui.AMBER, ui.NAVY, ui.RED, "#6C8E4E", "#7A6AA8", "#3A86A8", "#8A6D3B"]
    return base[:n]


def trend_chart(jj: pd.DataFrame, picks: list[str]):
    d = jj[jj["district_name"].isin(picks)]
    bands = pd.DataFrame({"a": [calc.OLD_YEARS[0] - 0.5, calc.RECENT_YEARS[0] - 0.5], "b": [calc.OLD_YEARS[1] + 0.5, calc.RECENT_YEARS[1] + 0.5],
                          "Period": ["1981-2010 baseline", "2011-2025 recent"]})
    shade = alt.Chart(bands).mark_rect(opacity=0.10).encode(
        x=alt.X("a:Q", title=None), x2="b:Q",
        color=alt.Color("Period:N", title=None, scale=alt.Scale(domain=["1981-2010 baseline", "2011-2025 recent"], range=["#6B7F8C", ui.AMBER])))
    line = alt.Chart(d).mark_line(strokeWidth=2).encode(
        x=alt.X("year:Q", title="Year", axis=alt.Axis(format="d", tickMinStep=5), scale=alt.Scale(nice=False)),
        y=alt.Y("jjas_mm:Q", title="June-September rainfall (mm)", scale=alt.Scale(zero=False)),
        color=alt.Color("district_name:N", title="District", scale=alt.Scale(domain=picks, range=_palette(len(picks)))),
        tooltip=[alt.Tooltip("district_name:N", title="District"), alt.Tooltip("year:Q", title="Year", format="d"),
                 alt.Tooltip("jjas_mm:Q", title="June-Sep (mm)", format=",.0f")])
    return alt.layer(shade, line).resolve_scale(color="independent").properties(height=340)


def compare_table(jj: pd.DataFrame, picks: list[str]) -> pd.DataFrame:
    rows = []
    for dname in picks:
        s = calc.rainfall_summary(jj[jj["district_name"] == dname][["year", "jjas_mm"]])
        rows.append({"District": dname, "1981-2010 mean (mm)": s["old_mean"], "2011-2025 mean (mm)": s["recent_mean"], "Change (%)": s["change_pct"],
                     "Deficient years": len(s["deficient_years"]), "Which years": ", ".join(str(y) for y in s["deficient_years"]) or "none",
                     "Years of data": s["n_old"] + s["n_recent"]})
    return pd.DataFrame(rows).round({"1981-2010 mean (mm)": 0, "2011-2025 mean (mm)": 0, "Change (%)": 1})


def change_chart(tab: pd.DataFrame):
    """Horizontal bars of the change in mean June-September rainfall per district: red = less rain, green = more."""
    d = tab.copy()
    d["Direction"] = ["Less rain" if v < 0 else "More rain" for v in d["Change (%)"]]
    return alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("District:N", title=None, sort=alt.EncodingSortField(field="Change (%)", order="ascending")),
        x=alt.X("Change (%):Q", title="Change in mean June-September rainfall, 1981-2010 to 2011-2025 (%)"),
        color=alt.Color("Direction:N", legend=None, scale=alt.Scale(domain=["Less rain", "More rain"], range=[ui.RED, ui.GREEN])),
        tooltip=["District:N", alt.Tooltip("Change (%):Q", format="+.1f"), alt.Tooltip("1981-2010 mean (mm):Q", format=",.0f"),
                 alt.Tooltip("2011-2025 mean (mm):Q", format=",.0f"), "Deficient years:Q"],
    ).properties(height=ui.plot_h(22 * len(d)))


def render(ctx):
    st_ = ctx.store
    ui.header("Rainfall Analytics", "June-September rainfall for Karnataka's districts, 1981-2025. This page reads the pre-aggregated monsoon table, not the daily data, "
                                    "and does not depend on the selected audit run.")
    jj = st_.jjas_all()
    if jj is None or jj.empty:
        ui.unavailable("rainfall series", "No June-September rainfall rows were found for Karnataka districts.",
                       "daily rainfall loaded with <code>db/load.py --p1</code>, and the view <code>mv_jjas_rainfall</code> refreshed")
        return
    jj = jj[~jj["district_name"].isin(EXCLUDED)]
    names = sorted(jj["district_name"].unique())
    dt = ctx.dtable
    code_name = {int(c): str(n) for c, n in zip(dt["census_code_2011"], dt["district_name"])}
    cur = code_name.get(st.session_state.get("sel_code"))
    picks = st.multiselect("Districts (up to 8)", names, default=[cur] if cur in names else names[:1], max_selections=8, key="rf_pick")
    if not picks:
        ui.note("Choose at least one district.")
        return

    t1, t3, t4 = st.tabs(["Monsoon trend", "Rain days and dry spells", "All Karnataka districts"])
    with t1:
        ui.section("June-September rainfall by year", "Each year's monsoon rainfall, with the 1981-2010 baseline and the 2011-2025 recent average the audit compares.")
        if len(picks) == 1:
            s = jj[jj["district_name"] == picks[0]][["year", "jjas_mm"]]
            summ = calc.rainfall_summary(s)
            ui.show_chart(rainfall_chart(s, summ, height=340))
            st.caption("Red points are recent years below 80% of the 1981-2010 mean.")
        else:
            ui.show_chart(trend_chart(jj, picks))
            st.caption("Shaded bands mark the 1981-2010 baseline and the 2011-2025 recent period.")
        ui.show_df(compare_table(jj, picks))

        recs = []
        for d in picks:
            sd = jj[jj["district_name"] == d][["year", "jjas_mm"]]
            thr = calc.rainfall_summary(sd)["threshold_mm"]
            for y, v in zip(sd["year"], sd["jjas_mm"]):
                if y >= calc.RECENT_YEARS[0] and thr is not None:
                    recs.append({"District": d, "Year": int(y), "Status": "Deficient" if float(v) < thr else "Not deficient"})
        years = pd.DataFrame(recs)
        if not years.empty:
            ui.section("Deficient years, 2011-2025", "Marks each recent year in red when June-September rainfall fell below 80% of the district's 1981-2010 mean.")
            strip = alt.Chart(years).mark_rect(cornerRadius=3).encode(
                x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=-90)), y=alt.Y("District:N", title=None),
                color=alt.Color("Status:N", title=None, scale=alt.Scale(domain=["Deficient", "Not deficient"], range=[ui.RED, "#CFE2DE"])),
                tooltip=["District:N", "Year:O", "Status:N"]).properties(height=ui.plot_h(max(60, 34 * len(picks))))
            ui.show_chart(strip)

    with t3:
        ui.section("Rainy days and monsoon dry spells", "Rainy days (2.5 mm or more, the IMD definition) per year, and the longest dry gap inside each June-September monsoon.")
        ci = st_.climate_indicators()
        if ci is None or ci.empty:
            ui.unavailable("rain days and dry spells", "The annual indicator table has no rows for Karnataka districts.",
                           "<code>annual_climate_indicators</code> loaded with <code>db/load.py --p1</code>")
        else:
            key = st.radio("Indicator", list(INDICATORS), format_func=INDICATORS.get, horizontal=True, key="rf_ind")
            d = ci[ci["district_name"].isin(picks)]
            ch = alt.Chart(d).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("year:Q", title="Calendar year", axis=alt.Axis(format="d", tickMinStep=5), scale=alt.Scale(nice=False)),
                y=alt.Y(f"{key}:Q", title=INDICATORS[key], scale=alt.Scale(zero=False)),
                color=alt.Color("district_name:N", title="District", scale=alt.Scale(domain=picks, range=_palette(len(picks)))),
                tooltip=[alt.Tooltip("district_name:N", title="District"), alt.Tooltip("year:Q", title="Year", format="d"), alt.Tooltip(f"{key}:Q", title=INDICATORS[key])]
            ).properties(height=330)
            ui.show_chart(ch)
            thin = d[d["observation_days"] < 360]
            st.caption("Rainy days are counted over the whole calendar year; the monsoon dry spell covers June-September only.")
            if len(thin):
                ui.note(f"{len(thin)} district-years in this selection have fewer than 360 observation days, so their counts may be understated "
                        f"(for example {', '.join(f'{r.district_name} {int(r.year)}' for r in thin.head(3).itertuples())}).", "warn")

    with t4:
        ui.section("Change in monsoon rainfall, all districts", "How much each district's average June-September rainfall changed from 1981-2010 to 2011-2025.")
        rule = st_.rain_rule_all()
        if rule is None or rule.empty:
            ui.unavailable("district rainfall rule", "The view <code>v_rainfall_rule</code> returned no Karnataka rows.")
        else:
            rule = rule[~rule["district_name"].isin(EXCLUDED)]
            tab = rule.rename(columns={"district_name": "District", "old_mean_mm": "1981-2010 mean (mm)", "recent_mean_mm": "2011-2025 mean (mm)",
                                       "change_pct": "Change (%)", "deficient_years": "Deficient years"}).sort_values("Change (%)")
            ui.show_chart(change_chart(tab))
            st.caption("Red: less rain in 2011-2025 than in 1981-2010. Green: more rain.")
            ui.show_df(tab, height=35 * (len(tab) + 1) + 3)  # tall enough for every row, so only the page scrolls
            st.caption("Sorted from the largest decrease. These are the same figures the rainfall rules in the checks use.")
