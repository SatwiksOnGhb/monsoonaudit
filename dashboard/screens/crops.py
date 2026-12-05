"""Crop Analytics: area, production and yield by crop and district, with the two windows the crop rules compare. Descriptive only; no forecasts."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import calc
import ui

ALL_D, ALL_S = "All Karnataka districts", "All seasons"
LO_O, HI_O = calc.crop_year_start(calc.CROP_OLD[0]), calc.crop_year_start(calc.CROP_OLD[1])
LO_R, HI_R = calc.crop_year_start(calc.CROP_RECENT[0]), calc.crop_year_start(calc.CROP_RECENT[1])
WINDOW_OLD = f"{calc.CROP_OLD[0]} to {calc.CROP_OLD[1]}"
WINDOW_RECENT = f"{calc.CROP_RECENT[0]} to {calc.CROP_RECENT[1]}"


def prepare(rows: pd.DataFrame):
    """Add the start year and keep the main unit of area and production (other units cannot be added together)."""
    d = rows.copy()
    d["start_year"] = d["crop_year"].map(calc.crop_year_start)
    d = d.dropna(subset=["start_year"])
    d["start_year"] = d["start_year"].astype(int)
    dropped = 0
    for col in ("area_unit", "production_unit"):
        if d[col].notna().any():
            main = d[col].mode().iloc[0]
            bad = d[col].notna() & (d[col] != main)
            dropped += int(bad.sum())
            d = d[~bad]
    return d, dropped


def yearly(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("start_year").agg(area=("area", lambda s: s.sum(min_count=1)), production=("production", lambda s: s.sum(min_count=1)),
                                    records=("crop_name", "size")).reset_index()
    g["yield_t_ha"] = np.where((g["area"] > 0) & g["production"].notna(), g["production"] / g["area"], np.nan)
    return g


def metric_chart(g: pd.DataFrame, col: str, title: str, color: str):
    # one explicit x range for both layers; otherwise the shaded bands pull the axis down to zero
    lo = min(float(g["start_year"].min()), LO_O - 0.5, LO_R - 0.5) if len(g) else LO_O - 0.5
    hi = max(float(g["start_year"].max()), HI_O + 0.5, HI_R + 0.5) if len(g) else HI_R + 0.5
    xs = alt.Scale(domain=[lo, hi], nice=False, zero=False)
    x = alt.X("start_year:Q", title="Crop year (start)", axis=alt.Axis(format="d", tickMinStep=2), scale=xs)
    bands = pd.DataFrame({"a": [LO_O - 0.5, LO_R - 0.5], "b": [HI_O + 0.5, HI_R + 0.5], "Window": [WINDOW_OLD, WINDOW_RECENT]})
    shade = alt.Chart(bands).mark_rect(opacity=0.12).encode(
        x=alt.X("a:Q", title=None, scale=xs), x2="b:Q",
        color=alt.Color("Window:N", title=None, legend=None, scale=alt.Scale(domain=[WINDOW_OLD, WINDOW_RECENT], range=["#6B7F8C", ui.AMBER])),
        tooltip=[alt.Tooltip("Window:N", title="Comparison window")])
    d = g.dropna(subset=[col])
    line = alt.Chart(d).mark_line(color=color, strokeWidth=2, point=alt.OverlayMarkDef(color=color, filled=True, size=40, opacity=1)).encode(
        x=x, y=alt.Y(f"{col}:Q", title=title, scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("start_year:Q", title="Crop year (start)", format="d"), alt.Tooltip(f"{col}:Q", title=title, format=",.2f")])
    return alt.layer(shade, line).properties(height=ui.plot_h(170) - 40)  # no legend here: the caption below names the two shaded windows


def window_table(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, name, nd in (("area", "Area (hectares)", 0), ("production", "Production (tonnes)", 0), ("yield_t_ha", "Yield (tonnes per hectare)", 2)):
        w = calc.crop_window_means(g, col)
        rows.append({"Measure": name, f"Mean, {WINDOW_OLD}": None if w["old"] is None else round(w["old"], nd),
                     f"Mean, {WINDOW_RECENT}": None if w["recent"] is None else round(w["recent"], nd),
                     "Change (%)": None if w["change_pct"] is None else round(w["change_pct"], 1),
                     "Years with data (old / recent)": f"{w['n_old']} / {w['n_recent']}"})
    return pd.DataFrame(rows)


def top_crops(d: pd.DataFrame, n=15) -> pd.DataFrame:
    g = d.groupby(["crop_name", "start_year"])["area"].sum(min_count=1).reset_index()
    old = g[(g["start_year"] >= LO_O) & (g["start_year"] <= HI_O)].groupby("crop_name")["area"].mean()
    rec = g[(g["start_year"] >= LO_R) & (g["start_year"] <= HI_R)].groupby("crop_name")["area"].mean()
    out = pd.DataFrame({"old": old, "recent": rec})
    out["change"] = (out["recent"] / out["old"] - 1) * 100
    out = out.sort_values("recent", ascending=False, na_position="last").head(n).reset_index()
    out.columns = ["Crop", f"Mean area, {WINDOW_OLD} (ha)", f"Mean area, {WINDOW_RECENT} (ha)", "Change (%)"]
    return out.round(1)


def render(ctx):
    st_ = ctx.store
    ui.header("Crop Analytics", "Area, production and yield from the crop records, compared between the two windows the crop rules use. "
                                "Descriptive only: nothing here is a forecast, a price or an advice.")
    raw = st_.crop_rows()
    if raw is None or raw.empty:
        ui.unavailable("crop records", "No crop records were found for Karnataka districts.", "<code>crop_records</code> loaded with <code>db/load.py --p1</code>")
        return
    d, dropped = prepare(raw)
    if d.empty:
        ui.unavailable("crop records", "The crop records have no readable crop year.")
        return

    dt = ctx.dtable
    code_name = {int(c): str(n) for c, n in zip(dt["census_code_2011"], dt["district_name"])}
    districts = sorted(d["district_name"].dropna().unique())
    cur = code_name.get(st.session_state.get("sel_code"))
    c1, c2, c3 = st.columns([1.3, 1, 1.3])
    dist = c1.selectbox("District", [ALL_D] + districts, index=(districts.index(cur) + 1) if cur in districts else 0, key="cr_district")
    d1 = d if dist == ALL_D else d[d["district_name"] == dist]
    season = c2.selectbox("Season", [ALL_S] + sorted(d1["season"].dropna().unique()), key="cr_season")
    d2 = d1 if season == ALL_S else d1[d1["season"] == season]
    order = d2.groupby("crop_name")["area"].sum(min_count=1).sort_values(ascending=False)
    crops = list(order.index)
    if not crops:
        ui.note("No crops for this district and season.", "warn")
        return
    crop = c3.selectbox("Crop (largest area first)", crops, key="cr_crop")
    dc = d2[d2["crop_name"] == crop]
    g = yearly(dc)

    ui.chips(f"{len(dc):,} records", f"crop years {int(g['start_year'].min())}-{int(g['start_year'].max())}", f"{g['start_year'].nunique()} years with records",
             f"area in {raw['area_unit'].mode().iloc[0]}" if raw["area_unit"].notna().any() else None,
             f"production in {raw['production_unit'].mode().iloc[0]}" if raw["production_unit"].notna().any() else None)
    if dropped:
        ui.note(f"{dropped:,} records use other units than the main one and are left out, because different units cannot be added together.", "warn")

    a, b, c = st.columns(3, gap="medium")
    with a:
        ui.show_chart(metric_chart(g, "area", "Area (hectares)", ui.FOREST))
    with b:
        ui.show_chart(metric_chart(g, "production", "Production (tonnes)", ui.TEAL))
    with c:
        ui.show_chart(metric_chart(g, "yield_t_ha", "Yield (tonnes per hectare)", ui.AMBER))
    st.caption(f"Shaded: {WINDOW_OLD} (grey) and {WINDOW_RECENT} (amber), the windows the crop rules compare. Years without records are gaps, not zeros. "
               "Yield is production divided by area, so it stays correct when districts are added together.")

    ui.section("Window comparison", f"Mean of the yearly values inside each window, for {ui.esc(crop)} in {ui.esc(dist)}, {ui.esc(season.lower() if season == ALL_S else season)}.")
    wt = window_table(g)
    ui.show_df(wt)
    w = calc.crop_window_means(g, "area")
    if w["n_recent"] == 0:
        ui.note(f"No records for this crop in {WINDOW_RECENT}. The rules answer not enough evidence for a crop with no recent data.", "warn")
    elif w["n_old"] == 0:
        ui.note(f"No records for this crop in {WINDOW_OLD}, so no change can be computed.", "warn")

    ui.section("Largest crops here", "Mean sown area per year inside each window. Areas of different seasons are added together when all seasons are shown.")
    ui.show_df(top_crops(d2), height=min(36 * 16 + 4, 580))
