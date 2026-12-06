"""MonsoonAudit dashboard (Streamlit + Folium), Karnataka only. Based on Person 1's app.py.

    streamlit run dashboard/app.py

Needs the database (db/load.py) and the EL_DB_* environment variables. Seven pages: Overview, District Explorer, Plan Audit,
Rainfall Analytics, Crop Analytics, Sowing Windows (Person 2's results), Model Evaluation. Every number comes from the database; a part that has no data says so.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import store  # noqa: E402
import ui  # noqa: E402
from screens import audit, crops, district, evaluation, overview, rainfall, sowing  # noqa: E402

st.set_page_config(page_title="MonsoonAudit: Karnataka", page_icon="🌧️", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

PAGES = {"Overview": overview, "District Explorer": district, "Plan Audit": audit, "Rainfall Analytics": rainfall,
         "Crop Analytics": crops, "Sowing Windows": sowing, "Model Evaluation": evaluation}

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    ui.md('<div class="ma-brand">Monsoon<span>Audit</span></div>'
          '<div class="ma-tag">Do district contingency plans still match recent rainfall and crop data? Karnataka.</div>')
    page = st.radio("Page", list(PAGES), key="page", label_visibility="collapsed")
    ui.md('<div class="ma-side-h">Run</div>')

runs = store.runs()
if runs.empty:
    st.warning("No Karnataka run in the database yet. Load one with: python db/load.py --run ka_normal runs/ka_normal")
    if page != "Model Evaluation":
        st.stop()
    ctx = SimpleNamespace(store=store, run_id=None, info=None, dtable=pd.DataFrame())
    PAGES[page].render(ctx)
    st.stop()

real = runs[~runs["planted"]]
names = list(real["name"]) or list(runs["name"])
with st.sidebar:  # open on the main run when it is loaded, otherwise on the newest one
    run_name = st.selectbox("Run", names, index=names.index("ka_normal") if "ka_normal" in names else 0, key="run_name", label_visibility="collapsed")
run_id = int(runs.loc[runs["name"] == run_name, "run_id"].iloc[0])
info = store.run_info(run_id).iloc[0]
dtable = store.district_table(run_id)

with st.sidebar:
    n_plans = len(dtable)
    ui.md(f'<div class="ma-runbox"><b>{ui.esc(run_name)}</b><br>model: {ui.esc(info["model"] or "n/a")}<br>'
          f'Verifier: {"on" if info["verifier"] else "off"}<br>districts audited: <b>{int(info["districts_in_run"])}</b> of {n_plans}</div>')
    ui.md('<div class="ma-side-h">About the numbers</div><div class="ma-tag">Freshness = supported ÷ (supported + contradicted). '
          'Claims with not enough evidence are left out of it, so always read it with the decided count and confidence.</div>')

# first visit: start on the district with the most checked claims, so the page opens on something informative
if "sel_code" not in st.session_state and not dtable.empty:
    best = dtable[dtable["in_run"]].sort_values("claims_checked", ascending=False)
    st.session_state["sel_code"] = int((best if len(best) else dtable)["census_code_2011"].iloc[0])

ctx = SimpleNamespace(store=store, run_id=run_id, run_name=run_name, info=info, dtable=dtable)

if page not in ("Model Evaluation", "Sowing Windows") and int(info["districts_in_run"]) < len(dtable):
    ui.note(f"This run covers {int(info['districts_in_run'])} of {len(dtable)} district plans so far. Districts not in the run show as 'Not in this run' "
            "and have no verdicts, so totals below describe the audited districts only.", "warn")

PAGES[page].render(ctx)
