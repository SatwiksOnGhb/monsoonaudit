"""Look and feel of the dashboard: palette, CSS, small HTML components (cards, pills, bars, notes, timeline) and chart helpers.

Rules for this file: no database access; every piece of text that comes from the database is HTML-escaped before it is placed in markup;
all HTML is built as single lines (a line that starts with 4 spaces would be shown as a code block by Markdown).
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------- palette
NAVY, NAVY_2 = "#0E2B3D", "#15384F"
TEAL, FOREST = "#1B7F79", "#2F6B4F"
BG, CARD, BORDER = "#F5F6F2", "#FFFFFF", "#E2E6E3"
TEXT, MUTED = "#1B2A33", "#5E6E76"
SLATE = "#6B7F8C"
GREEN, RED, AMBER = "#2F7D5B", "#B24A3F", "#B7791F"
GREEN_BG, RED_BG, AMBER_BG, SLATE_BG = "#E4F1EA", "#F7E4E1", "#FBF0D9", "#EAEFF2"
NO_DATA, NOT_IN_RUN = "#D5DBDD", "#ECEFF0"

VERDICTS = {  # label -> (icon, text, colour, tint)
    "supported": ("✓", "Supported", GREEN, GREEN_BG),
    "contradicted": ("✕", "Contradicted", RED, RED_BG),
    "not_enough_evidence": ("?", "Not enough evidence", AMBER, AMBER_BG),
}
NO_VERDICT = ("–", "Not checked", SLATE, SLATE_BG)
CONF_COLOR = {"high": (GREEN, GREEN_BG), "medium": (AMBER, AMBER_BG), "low": (RED, RED_BG)}

_VER = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _VER >= (1, 50) else {"use_container_width": True}


def esc(x) -> str:
    return html.escape("" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x), quote=True)


def md(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# ----------------------------------------------------------------------------- number formats
def fmt_int(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{int(x):,}"


def fmt_num(x, nd=1, suffix="") -> str:
    return "n/a" if x is None or pd.isna(x) else f"{float(x):,.{nd}f}{suffix}"


def fmt_pct(x, nd=1) -> str:
    return fmt_num(x, nd, "%")


def fmt_signed(x, nd=1, suffix="%") -> str:
    return "n/a" if x is None or pd.isna(x) else f"{float(x):+,.{nd}f}{suffix}"


# ----------------------------------------------------------------------------- CSS
CSS = f"""
<style>
html, body, .stApp {{
  font-family: Inter, "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
}}
button, input, textarea, select {{ font-family: inherit; }}
.stApp {{ background: {BG}; color: {TEXT}; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1480px; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"], #MainMenu, footer {{ visibility: hidden; height: 0; }}
h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.01em; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, {NAVY_2} 100%); }}
section[data-testid="stSidebar"] * {{ color: #E4EDF1; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.14); }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {{ background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.2); }}
section[data-testid="stSidebar"] [data-baseweb="select"] * {{ color: #F2F7F9 !important; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] div[role="group"] {{ background: rgba(255,255,255,.09) !important; border-color: rgba(255,255,255,.22) !important; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] input {{ color: #F2F7F9 !important; -webkit-text-fill-color: #F2F7F9 !important; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {{ fill: #CFE0E8; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 2px; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{ padding: 8px 12px; border-radius: 9px; width: 100%; cursor: pointer; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: rgba(255,255,255,.08); }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{ background: {TEAL}; }}
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {{ display: none; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stAppDeployButton"], [data-testid="stToolbar"] .stAppDeployButton, .stDeployButton {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {{ font-size: 14.5px; font-weight: 550; }}
.ma-brand {{ font-size: 21px; font-weight: 700; letter-spacing: -0.02em; color: #fff; margin: 2px 0 0; }}
.ma-brand span {{ color: #7FD1C7; }}
.ma-tag {{ font-size: 12.5px; color: #B9CBD4; line-height: 1.45; margin: 4px 0 14px; }}
.ma-side-h {{ font-size: 10.5px; letter-spacing: .09em; text-transform: uppercase; color: #8FA8B5; margin: 14px 0 4px; font-weight: 650; }}
.ma-runbox {{ background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12); border-radius: 10px; padding: 9px 11px; font-size: 12.5px; line-height: 1.5; color: #D6E3E9; }}
.ma-runbox b {{ color: #fff; }}

/* page header */
.ma-title {{ font-size: 28px; font-weight: 700; letter-spacing: -0.02em; margin: 0; color: {TEXT}; }}
.ma-subtitle {{ font-size: 14.5px; color: {MUTED}; margin: 2px 0 14px; max-width: 980px; line-height: 1.5; }}
.ma-section {{ font-size: 17px; font-weight: 650; margin: 22px 0 2px; color: {TEXT}; }}
.ma-section-sub {{ font-size: 13px; color: {MUTED}; margin: 0 0 10px; line-height: 1.5; }}

/* cards */
.ma-card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(14,43,61,.05); }}
.ma-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 4px 0 14px; }}
.ma-grid.wide {{ grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); }}
.ma-metric {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 13px 16px 12px; box-shadow: 0 1px 2px rgba(14,43,61,.05); border-left: 4px solid {SLATE}; }}
.ma-metric .lab {{ font-size: 11px; letter-spacing: .07em; text-transform: uppercase; color: {MUTED}; font-weight: 650; }}
.ma-metric .val {{ font-size: 29px; font-weight: 700; letter-spacing: -0.02em; color: {TEXT}; line-height: 1.15; margin-top: 3px; }}
.ma-metric .sub {{ font-size: 12.5px; color: {MUTED}; margin-top: 3px; line-height: 1.4; }}
.ma-metric.t-green {{ border-left-color: {GREEN}; }} .ma-metric.t-red {{ border-left-color: {RED}; }}
.ma-metric.t-amber {{ border-left-color: {AMBER}; }} .ma-metric.t-teal {{ border-left-color: {TEAL}; }}
.ma-card h4 {{ margin: 0 0 6px; font-size: 14px; font-weight: 650; }}
.ma-kv {{ display: grid; grid-template-columns: auto 1fr; gap: 4px 14px; font-size: 13.2px; }}
.ma-kv .k {{ color: {MUTED}; }} .ma-kv .v {{ color: {TEXT}; font-weight: 550; text-align: right; word-break: break-word; }}

/* pills and chips */
.ma-pill {{ display: inline-flex; align-items: center; gap: 5px; padding: 2px 10px; border-radius: 999px; font-size: 12.5px; font-weight: 650; white-space: nowrap; }}
.ma-pill i {{ font-style: normal; font-weight: 800; }}
.ma-chip {{ display: inline-block; padding: 2px 9px; border-radius: 6px; background: {SLATE_BG}; color: #3F5360; font-size: 12px; font-weight: 550; margin: 0 5px 5px 0; }}

/* bars */
.ma-bar {{ display: flex; height: 11px; border-radius: 6px; overflow: hidden; background: #E6EAE8; }}
.ma-bar > div {{ height: 100%; }}
.ma-legend {{ display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: {MUTED}; margin-top: 6px; }}
.ma-legend span::before {{ content: ""; display: inline-block; width: 9px; height: 9px; border-radius: 3px; margin-right: 5px; background: var(--c); vertical-align: -1px; }}
.ma-gauge {{ position: relative; height: 12px; border-radius: 7px; background: linear-gradient(90deg, #E9D9B4, #9CC9B8 50%, {TEAL}); margin: 10px 0 4px; }}
.ma-gauge b {{ position: absolute; top: -4px; width: 4px; height: 20px; border-radius: 2px; background: {NAVY}; transform: translateX(-2px); }}
.ma-ramp {{ height: 10px; border-radius: 5px; margin-top: 6px; }}
.ma-ramp-lab {{ display: flex; justify-content: space-between; font-size: 11.5px; color: {MUTED}; margin-top: 3px; }}

/* notes and unavailable states */
.ma-note {{ border-left: 3px solid {SLATE}; background: {SLATE_BG}; border-radius: 8px; padding: 9px 13px; font-size: 13px; line-height: 1.5; color: #33444E; margin: 8px 0; }}
.ma-note.warn {{ border-left-color: {AMBER}; background: {AMBER_BG}; color: #5B4310; }}
.ma-note.bad {{ border-left-color: {RED}; background: {RED_BG}; color: #5E2620; }}
.ma-note.good {{ border-left-color: {GREEN}; background: {GREEN_BG}; color: #1F4D39; }}
.ma-unavail {{ border: 1.5px dashed #AEBBC4; background: #F1F4F6; border-radius: 12px; padding: 16px 18px; margin: 8px 0; }}
.ma-unavail .h {{ font-size: 14px; font-weight: 650; color: #3F5360; }}
.ma-unavail .b {{ font-size: 13px; color: {MUTED}; margin-top: 4px; line-height: 1.5; }}
.ma-unavail code {{ background: #E3E9ED; padding: 1px 6px; border-radius: 5px; font-size: 12px; }}

/* audit trail */
.ma-steps {{ position: relative; margin: 4px 0 0 4px; padding-left: 22px; border-left: 2px solid #D2DBDF; }}
.ma-step {{ position: relative; padding: 0 0 14px 6px; }}
.ma-step::before {{ content: ""; position: absolute; left: -30px; top: 3px; width: 14px; height: 14px; border-radius: 50%; background: var(--c, {SLATE}); border: 3px solid {BG}; box-shadow: 0 0 0 1.5px var(--c, {SLATE}); }}
.ma-step .t {{ font-size: 13.5px; font-weight: 650; color: {TEXT}; }}
.ma-step .d {{ font-size: 12.8px; color: {MUTED}; margin-top: 1px; line-height: 1.5; }}

/* claim text */
.ma-claim {{ font-size: 16.5px; line-height: 1.5; font-weight: 550; color: {TEXT}; margin: 8px 0 8px; }}
.ma-expl {{ background: #F8FAF9; border: 1px solid {BORDER}; border-radius: 10px; padding: 11px 14px; font-size: 13.6px; line-height: 1.6; color: #26363F; }}
.ma-legend-map {{ margin: 2px 0 6px; max-width: 420px; }}

button[data-baseweb="tab"] p {{ font-size: 14px; font-weight: 600; }}
div[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; overflow: hidden; }}
</style>
"""


def inject_css() -> None:
    md(CSS)


# ----------------------------------------------------------------------------- components
def header(title: str, subtitle: str = "") -> None:
    md(f'<div class="ma-title">{esc(title)}</div>' + (f'<div class="ma-subtitle">{esc(subtitle)}</div>' if subtitle else ""))


def section(title: str, sub: str = "") -> None:
    md(f'<div class="ma-section">{esc(title)}</div>' + (f'<div class="ma-section-sub">{sub}</div>' if sub else ""))


def metric_card(label, value, sub="", tone="") -> str:
    """HTML for one metric card. `sub` may contain trusted markup; escape database text before passing it."""
    return (f'<div class="ma-metric t-{tone}"><div class="lab">{esc(label)}</div><div class="val">{value}</div>'
            + (f'<div class="sub">{sub}</div>' if sub else "") + "</div>")


def cards(items: list[dict]) -> None:
    """items: dicts with label, value, sub, tone. Rendered as one responsive grid."""
    md('<div class="ma-grid">' + "".join(metric_card(i["label"], i["value"], i.get("sub", ""), i.get("tone", "")) for i in items) + "</div>")


def verdict_pill(label, with_text=True) -> str:
    icon, text, color, tint = VERDICTS.get(label, NO_VERDICT)
    return f'<span class="ma-pill" style="color:{color};background:{tint}"><i>{icon}</i>{esc(text) if with_text else ""}</span>'


def verdict_text(label) -> str:
    icon, text, _, _ = VERDICTS.get(label, NO_VERDICT)
    return f"{icon} {text}"


def conf_pill(conf) -> str:
    if not conf:
        return f'<span class="ma-pill" style="color:{SLATE};background:{SLATE_BG}">n/a</span>'
    color, tint = CONF_COLOR.get(conf, (SLATE, SLATE_BG))
    return f'<span class="ma-pill" style="color:{color};background:{tint}">{esc(str(conf).capitalize())} confidence</span>'


def chip(text) -> str:
    return f'<span class="ma-chip">{esc(text)}</span>'


def chips(*texts) -> None:
    md("".join(chip(t) for t in texts if t not in (None, "")))


def stacked_bar(parts: list[tuple[str, float, str]], legend: bool = True) -> str:
    """parts: (label, value, colour). Returns the bar HTML; widths are shares of the total."""
    total = sum(max(float(v), 0) for _, v, _ in parts)
    if total <= 0:
        return f'<div class="ma-bar"></div>'
    segs = "".join(f'<div style="width:{100 * max(float(v), 0) / total:.3f}%;background:{c}" title="{esc(l)}: {int(v):,}"></div>' for l, v, c in parts)
    leg = ""
    if legend:
        leg = '<div class="ma-legend">' + "".join(f'<span style="--c:{c}">{esc(l)} <b>{int(v):,}</b></span>' for l, v, c in parts) + "</div>"
    return f'<div class="ma-bar">{segs}</div>{leg}'


def verdict_bar(supported, contradicted, nee) -> str:
    return stacked_bar([("Supported", supported or 0, GREEN), ("Contradicted", contradicted or 0, RED), ("Not enough evidence", nee or 0, AMBER)])


def gauge(value, lo=0, hi=100) -> str:
    if value is None or pd.isna(value):
        return ""
    pos = 100 * (float(value) - lo) / (hi - lo)
    return f'<div class="ma-gauge"><b style="left:{max(0, min(100, pos)):.1f}%"></b></div>'


def note(text: str, kind: str = "") -> None:
    """Callout. `text` may contain trusted markup; escape database text before passing it."""
    md(f'<div class="ma-note {kind}">{text}</div>')


def unavailable(title: str, reason: str, needs: str = "") -> None:
    """The standard 'this cannot be shown' state: says why, and what would be needed. Nothing is invented in its place."""
    md(f'<div class="ma-unavail"><div class="h">Not available: {esc(title)}</div><div class="b">{reason}'
       + (f"<br>Needed: {needs}" if needs else "") + "</div></div>")


def kv_card(title: str, rows: list[tuple[str, str]]) -> None:
    """rows: (key, value HTML). Values are rendered as given; escape database text before passing it."""
    body = "".join(f'<div class="k">{esc(k)}</div><div class="v">{v}</div>' for k, v in rows)
    md(f'<div class="ma-card"><h4>{esc(title)}</h4><div class="ma-kv">{body}</div></div>')


def steps(items: list[tuple[str, str, str]]) -> None:
    """Vertical audit trail. items: (title, detail HTML, colour)."""
    md('<div class="ma-steps">' + "".join(f'<div class="ma-step" style="--c:{c}"><div class="t">{esc(t)}</div><div class="d">{d}</div></div>'
                                          for t, d, c in items) + "</div>")


def ramp(colors: list[str], left: str, right: str, mid: str = "") -> None:
    grad = ", ".join(colors)
    md(f'<div class="ma-legend-map"><div class="ma-ramp" style="background:linear-gradient(90deg,{grad})"></div>'
       f'<div class="ma-ramp-lab"><span>{esc(left)}</span><span>{esc(mid)}</span><span>{esc(right)}</span></div>'
       f'<div class="ma-legend" style="margin-top:4px"><span style="--c:{NO_DATA}">No value for this metric</span>'
       f'<span style="--c:{NOT_IN_RUN}">Not in this run</span></div></div>')


# ----------------------------------------------------------------------------- tables
def show_df(df: pd.DataFrame, height=None, **kw):
    kw.setdefault("hide_index", True)
    if height:
        kw["height"] = height
    return st.dataframe(df, **STRETCH, **kw)


def select_rows(df: pd.DataFrame, key: str, height=None, **kw):
    """st.dataframe with single-row selection. Returns the selected positional row index, or None.
    The first row is the default when nothing is selected (the caller handles None). Needs Streamlit 1.35 or newer."""
    kw.setdefault("hide_index", True)
    if height:
        kw["height"] = height
    try:
        ev = st.dataframe(df, key=key, on_select="rerun", selection_mode="single-row", **STRETCH, **kw)
    except TypeError:
        st.dataframe(df, **STRETCH, **kw)
        return None
    rows = ev.selection.rows if ev is not None and hasattr(ev, "selection") else []
    return rows[0] if rows else None


def button(label: str, **kw):
    return st.button(label, **STRETCH, **kw)


# ----------------------------------------------------------------------------- JSON helpers (evidence values come from jsonb as text)
def parse_json(text):
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return None
    if isinstance(text, (dict, list, int, float, bool)):
        return text
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def short_json(obj, limit: int = 160) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[: limit - 1] + "…"


# ----------------------------------------------------------------------------- charts
CHART_PAD = 105  # px for the x axis, its title and the bottom legend


def plot_h(plot_px: float) -> int:
    """Chart height to pass to Altair for a plot area of about `plot_px`.
    Streamlit fits the whole chart (axes and legend included) into the height, so small charts need this padding."""
    return int(plot_px + CHART_PAD)


def style_chart(chart):
    """Common look for Altair charts: no frame, light grid, our fonts."""
    return (chart.configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#E4E8E6", domainColor="#C9D1D4", tickColor="#C9D1D4",
                            labelFontSize=11.5, titleFontSize=12, titleFontWeight=600)
            .configure_legend(labelColor=MUTED, titleColor=MUTED, labelFontSize=11.5, titleFontSize=12, orient="bottom")
            .configure_title(color=TEXT, fontSize=14, fontWeight=600, anchor="start"))


def show_chart(chart, key=None):
    return st.altair_chart(style_chart(chart), **STRETCH, **({"key": key} if key else {}))


# ----------------------------------------------------------------------------- colour scales (used by the map)
def _rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def scale_color(stops: list[str], t: float) -> str:
    """Colour at position t (0..1) on a list of hex stops, linear in RGB."""
    t = max(0.0, min(1.0, float(t)))
    pos = t * (len(stops) - 1)
    i = min(int(pos), len(stops) - 2)
    f = pos - i
    a, b = _rgb(stops[i]), _rgb(stops[i + 1])
    return "#%02X%02X%02X" % tuple(round(a[k] + (b[k] - a[k]) * f) for k in range(3))


# ----------------------------------------------------------------------------- navigation and shared selection (session state)
def goto(page: str, code=None, audit_code=None) -> None:
    """Button callback: switch page, optionally carrying the selected district over."""
    st.session_state["page"] = page
    if code is not None:
        st.session_state["sel_code"] = int(code)
    if audit_code is not None:
        st.session_state["audit_code"] = int(audit_code)


def district_select(options: dict, key: str, label: str = "District", state_key: str = "sel_code", container=None):
    """Selectbox of census_code -> name that shares its value across pages through st.session_state[state_key].

    The canonical value is the session state entry; the widget is re-synchronised from it before it is drawn, so a click on the map
    (which changes the entry) and a change in the box (an on_change callback writes the entry) cannot disagree.
    """
    codes = list(options)
    cur = st.session_state.get(state_key)
    if cur not in codes:
        cur = codes[0]
    st.session_state[state_key] = cur
    st.session_state[key] = cur

    def _changed():
        st.session_state[state_key] = st.session_state[key]

    (container or st).selectbox(label, codes, format_func=lambda c: options[c], key=key, on_change=_changed)
    return st.session_state[state_key]


# ----------------------------------------------------------------------------- offline map libraries
ASSETS = Path(__file__).parent / "assets"
LEAFLET_JS, LEAFLET_CSS = ASSETS / "leaflet-1.9.4.min.js", ASSETS / "leaflet-1.9.4.css"


@st.cache_resource
def _leaflet_data_links():
    """Leaflet (BSD-2, shipped in dashboard/assets) as data: addresses, so the map needs no internet connection."""
    if not (LEAFLET_JS.exists() and LEAFLET_CSS.exists()):
        return None
    b64 = lambda p: base64.b64encode(p.read_bytes()).decode("ascii")
    return ("data:text/javascript;base64," + b64(LEAFLET_JS), "data:text/css;base64," + b64(LEAFLET_CSS))


def make_offline(folium_map):
    """Make a Folium map load the bundled Leaflet instead of web addresses (CDN). Falls back to Folium's defaults if the files are missing."""
    links = _leaflet_data_links()
    if links:
        folium_map.default_js = [("leaflet", links[0])]
        folium_map.default_css = [("leaflet_css", links[1])]
    return folium_map
