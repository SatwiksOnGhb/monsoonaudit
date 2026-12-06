"""District Explorer: one district in detail. Freshness with its confidence and coverage, verdict counts, rainfall history, claims."""
from __future__ import annotations

import os

import altair as alt
import pandas as pd
import streamlit as st

import ask
import calc
import ui
from screens.shared import district_options, f, i

VERDICT_ORDER = ["supported", "contradicted", "not_enough_evidence"]
VERDICT_COLORS = [ui.GREEN, ui.RED, ui.AMBER]
VERDICT_NAMES = {k: v[1] for k, v in ui.VERDICTS.items()}


def plan_url(store, code):
    links = store.plan_links()
    hit = links[links["census_code_2011"] == code]
    return None if hit.empty else str(hit["url"].iloc[0])


def plan_link_button(store, code, label="Open plan PDF"):
    url = plan_url(store, code)
    if not url:
        st.caption("No plan PDF address on file for this district.")
        return
    st.link_button(label, url, **ui.STRETCH)


def rainfall_chart(series: pd.DataFrame, summ: dict, height=300):
    """June-September rainfall per year with the two period means, the 80% line and the deficient years marked."""
    d = series.copy()
    d["deficient"] = d["year"].isin(summ["deficient_years"])
    d["Year"] = d["year"]
    x = alt.X("year:Q", title="Year", axis=alt.Axis(format="d", tickMinStep=5), scale=alt.Scale(nice=False))
    y = alt.Y("jjas_mm:Q", title="June-September rainfall (mm)", scale=alt.Scale(zero=False))
    tip = [alt.Tooltip("year:Q", title="Year", format="d"), alt.Tooltip("jjas_mm:Q", title="June-Sep (mm)", format=",.0f")]
    line = alt.Chart(d).mark_line(color=ui.TEAL, strokeWidth=2).encode(x=x, y=y)
    pts = alt.Chart(d[~d["deficient"]]).mark_point(filled=True, size=46, opacity=1, color=ui.TEAL).encode(x=x, y=y, tooltip=tip)
    layers = [line, pts]
    if d["deficient"].any():  # recent years below 80% of the baseline mean, drawn in red
        layers.append(alt.Chart(d[d["deficient"]]).mark_point(filled=True, size=90, opacity=1, color=ui.RED).encode(
            x=x, y=y, tooltip=tip + [alt.Tooltip("jjas_mm:Q", title="Below 80% of 1981-2010 mean", format=",.0f")]))
    rules = []
    if summ["old_mean"] is not None:
        rules.append({"series": "1981-2010 mean", "x": OLD_X[0], "x2": OLD_X[1], "y": summ["old_mean"]})
        rules.append({"series": "80% of 1981-2010 mean", "x": RECENT_X[0], "x2": RECENT_X[1], "y": summ["threshold_mm"]})
    if summ["recent_mean"] is not None:
        rules.append({"series": "2011-2025 mean", "x": RECENT_X[0], "x2": RECENT_X[1], "y": summ["recent_mean"]})
    if rules:
        r = pd.DataFrame(rules)
        names = ["1981-2010 mean", "2011-2025 mean", "80% of 1981-2010 mean"]
        col = alt.Color("series:N", title=None, scale=alt.Scale(domain=names, range=[ui.NAVY, ui.AMBER, "#8A9AA3"]))
        dash = alt.StrokeDash("series:N", legend=None, scale=alt.Scale(domain=names, range=[[1, 0], [7, 4], [2, 3]]))
        layers.append(alt.Chart(r).mark_rule(strokeWidth=2).encode(x=alt.X("x:Q"), x2="x2:Q", y="y:Q", color=col, strokeDash=dash))
    # independent colour scale: otherwise the legend of the rule layer is dropped when layered with unencoded marks
    return alt.layer(*layers).resolve_scale(color="independent").properties(height=height)


OLD_X, RECENT_X = calc.OLD_YEARS, calc.RECENT_YEARS


def claims_for(ctx, code) -> pd.DataFrame:
    a = ctx.store.audit_rows(ctx.run_id)
    a = a[(a["census_code_2011"] == code) & a["label"].notna()].copy()
    a["Claim"] = a.apply(lambda r: r["statement"] + (f"  [{r['crop_variant']}]" if r["crop_variant"] else ""), axis=1)
    return a


EXAMPLES = ["Which claims in this district are contradicted, and why?", "Has rainfall fallen compared with the old average?",
            "Which claims could not be checked, and what is missing?"]


def ask_box(ctx, code, name, cl):
    """Question box: the model answers only from this district's audit data; numbers in the answer are checked against that data."""
    ui.section("Ask about this district", "Answers use only the audit data on this page. Slow on a laptop (up to a minute). Check the numbers it quotes.")
    with st.form(f"de_ask_form_{code}"):
        q = st.text_input("Your question", key=f"de_ask_q_{code}", max_chars=ask.MAX_QUESTION, placeholder=EXAMPLES[0])
        go = st.form_submit_button("Ask")
    st.caption("Examples: " + "  |  ".join(EXAMPLES))
    key = f"de_ask_ans_{code}"
    if go:
        expl = {}
        for r in cl.itertuples():
            vid = getattr(r, "verdict_id", None)
            if vid is not None and pd.notna(vid):
                d = ctx.store.verdict_detail(int(vid))
                if d is not None and not d.empty:
                    expl[r.claim_id] = d["explanation"].iloc[0]
        rain = ctx.store.rainfall(name)
        summ = calc.rainfall_summary(rain) if rain is not None and not rain.empty else None
        text, ids = ask.build_context(name, code, cl, expl, summ)
        with st.spinner("Thinking... the local model can take up to a minute."):
            res = ask.ask(q, text, ask.get_llm())
        res["ids"], res["q"] = ids, q
        st.session_state[key] = res
    res = st.session_state.get(key)
    if not res:
        return
    if res["error"]:
        ui.note(ui.esc(res["error"]), "warn")
        return
    ui.md(f'<div class="ma-card"><div class="ma-section-sub" style="margin:0 0 6px">Question: {ui.esc(res["q"])}</div>{ui.esc(res["answer"])}</div>')
    if res["unmatched"]:
        ui.note("Not in the audit data, so do not trust: " + ui.esc(", ".join(f"{x:g}" for x in res["unmatched"])), "warn")
    used = ask.cited_ids(res["answer"], res["ids"])
    if used:
        st.caption("Claims used: " + ", ".join(used))


def render(ctx):
    st_ = ctx.store
    dt = ctx.dtable
    opts = district_options(dt)
    ui.header("District Explorer", "One district: how fresh its plan looks, how sure we are, and the data behind it.")
    c1, c2, c3 = st.columns([2, 1, 1])
    code = ui.district_select(opts, key="de_pick", label="District", container=c1)
    row = dt[dt["census_code_2011"] == code].iloc[0]
    with c2:
        st.write("")
        plan_link_button(st_, code, "Open the plan PDF")
    with c3:
        st.write("")
        st.button("Review claims in Plan Audit", on_click=ui.goto, args=("Plan Audit", code, code), **ui.STRETCH, key="de_go_audit")

    in_run = bool(row["in_run"])
    s, c, n_nee, n = i(row["supported"]), i(row["contradicted"]), i(row["not_enough_evidence"]), i(row["verdicts"])
    d = calc.decided(s, c)
    ui.chips(f"Census code {code}", f"Plan {row['plan_id']}" if isinstance(row["plan_id"], str) else None,
             f"{i(row['claims_extracted'])} claims extracted", f"{i(row['claims_checkable'])} checkable", f"{i(row['claims_nee_by_rule'])} not enough evidence by rule",
             f"{i(row['claims_not_checkable'])} not checkable")

    # ------------------------------------------------------------------ score, confidence, decided: always together
    if not in_run:
        ui.note("This district is not in the selected run yet, so there are no verdicts and no freshness score. The rainfall history below does not depend on the run.", "warn")
    else:
        fr = f(row["freshness_score"])
        conf = row["confidence"] if isinstance(row["confidence"], str) else None
        nee_share = calc.share(n_nee, n)
        score_card = (f'<div class="ma-metric t-teal"><div class="lab">Freshness score</div>'
                      f'<div class="val">{"Not scored" if fr is None else f"{fr:.1f}"}</div>{ui.gauge(fr)}'
                      f'<div class="sub">{(f"{s} supported ÷ {d} decided × 100") if fr is not None else f"Only {d} decided verdicts. A score needs at least {calc.MIN_DECIDED}."}</div>'
                      f'<div class="sub" style="margin-top:6px">Verdicts with not enough evidence are not in this ratio.</div></div>')
        conf_card = (f'<div class="ma-metric t-amber"><div class="lab">Confidence</div><div class="val" style="font-size:24px">{ui.conf_pill(conf)}</div>'
                     f'<div class="sub" style="margin-top:8px">{n_nee} of {n} verdicts have not enough evidence ({ui.fmt_pct(nee_share, 0)}).</div>'
                     f'<div class="sub">High: under 20%. Medium: up to 40%. Low: above 40%.</div></div>')
        decided_card = (f'<div class="ma-metric"><div class="lab">Decided verdicts</div><div class="val">{d}</div>'
                        f'<div class="sub">{s} supported + {c} contradicted, out of {n} verdicts.</div>'
                        f'<div class="sub" style="margin-top:6px">{i(row["claims_checked"])} distinct claims sit behind the {n} verdicts '
                        f'(a claim that names several crops gets one verdict per crop).</div></div>')
        # one grid, so the three cards always have the same height
        ui.md('<div class="ma-grid wide">' + score_card + conf_card + decided_card + "</div>")
        st.write("")
        ui.cards([
            {"label": "✓ Supported", "value": s, "sub": ui.fmt_pct(calc.share(s, n), 0) + " of verdicts", "tone": "green"},
            {"label": "✕ Contradicted", "value": c, "sub": ui.fmt_pct(calc.share(c, n), 0) + " of verdicts", "tone": "red"},
            {"label": "? Not enough evidence", "value": n_nee, "sub": ui.fmt_pct(nee_share, 0) + " of verdicts", "tone": "amber"},
            {"label": "Verifier disputed", "value": i(row["disputed"]), "sub": "Judge and code rule check disagreed"},
        ])
        ui.md(ui.verdict_bar(s, c, n_nee))

    # ------------------------------------------------------------------ rainfall
    ui.section("June-September rainfall, 1981-2025",
               "Annual total for the monsoon months. A recent year is marked deficient when it is below 80% of the 1981-2010 mean.")
    name = str(row["district_name"])
    rain = st_.rainfall(name)
    rain = rain if rain is not None else pd.DataFrame(columns=["year", "jjas_mm"])
    if rain.empty:
        ui.unavailable("rainfall series", f"No June-September series was found for {ui.esc(name)}.", "daily rainfall loaded for this district (<code>db/load.py --p1</code>)")
    else:
        summ = calc.rainfall_summary(rain)
        lc, rc = st.columns([2.2, 1], gap="large")
        with lc:
            ui.show_chart(rainfall_chart(rain, summ))
        with rc:
            dfy = ", ".join(str(y) for y in summ["deficient_years"]) or "none"
            ch = summ["change_pct"]
            tone = "amber" if (ch is not None and ch < 0) else "teal"
            ui.cards([
                {"label": "1981-2010 mean", "value": ui.fmt_num(summ["old_mean"], 0, " mm"), "sub": f"{summ['n_old']} years of data"},
                {"label": "2011-2025 mean", "value": ui.fmt_num(summ["recent_mean"], 0, " mm"), "sub": f"{summ['n_recent']} years of data"},
                {"label": "Change", "value": ui.fmt_signed(ch), "sub": "Recent mean against 1981-2010 mean", "tone": tone},
                {"label": "Deficient recent years", "value": len(summ["deficient_years"]), "sub": ui.esc(dfy), "tone": "amber" if summ["deficient_years"] else ""},
            ])
        if summ["n_old"] < 10 or summ["n_recent"] < 5:
            ui.note(f"Short series: {summ['n_old']} baseline years and {summ['n_recent']} recent years. The decision rules ask for at least 10 and 5.", "warn")
        view_rule = st_.rainfall_rule(name)
        if not view_rule.empty and pd.notna(view_rule["old_mean_mm"].iloc[0]):
            vr = view_rule.iloc[0]
            if abs(float(vr["old_mean_mm"]) - (summ["old_mean"] or 0)) > 0.2 or int(vr["deficient_years"]) != len(summ["deficient_years"]):
                ui.note("The chart statistics and the database rainfall rule view differ slightly. The view is the one the checks used.", "warn")

    # ------------------------------------------------------------------ claims
    if in_run:
        cl = claims_for(ctx, code)
        ui.section("Claims and verdicts", "What the plan says, and what the agents concluded. Open Plan Audit for the evidence behind each one.")
        if cl.empty:
            ui.note("No claims with a verdict for this district in this run.")
        else:
            dist = cl.groupby(["claim_type", "label"]).size().reset_index(name="n")
            dist["Verdict"] = dist["label"].map(VERDICT_NAMES)
            chart = (alt.Chart(dist).mark_bar().encode(
                y=alt.Y("claim_type:N", sort="-x", title=None),
                x=alt.X("n:Q", title="Verdicts", stack="zero", axis=alt.Axis(tickMinStep=1, format="d")),
                color=alt.Color("Verdict:N", title=None, scale=alt.Scale(domain=[VERDICT_NAMES[k] for k in VERDICT_ORDER], range=VERDICT_COLORS)),
                tooltip=[alt.Tooltip("claim_type:N", title="Claim type"), "Verdict:N", alt.Tooltip("n:Q", title="Verdicts")])
                .properties(height=ui.plot_h(max(80, 34 * dist["claim_type"].nunique()))))
            ui.show_chart(chart)
            pick = st.multiselect("Show verdicts", VERDICT_ORDER, default=VERDICT_ORDER, format_func=lambda k: ui.verdict_text(k), key="de_verdicts")
            shown = cl[cl["label"].isin(pick)]
            tab = pd.DataFrame({"Verdict": shown["label"].map(ui.verdict_text), "Claim type": shown["claim_type"], "Claim": shown["Claim"],
                                "Page": shown["page"], "Verifier": shown["verifier"], "Rounds": shown["rounds"], "Evidence items": shown["n_evidence"]})
            st.caption(f"{len(tab)} of {len(cl)} verdicts shown")
            ui.show_df(tab)

        # -------------------------------------------------------------- draft updates (kept from the first dashboard)
        ui.section("Draft plan updates", "Written by an LLM from the audit. Nobody has reviewed or validated these; they are suggestions, not advice.")
        dr = st_.drafts(ctx.run_id, code)
        if dr is None or dr.empty:
            st.caption("No draft updates for this district in this run.")
        else:
            for r in dr.itertuples():
                if r.update_text:
                    ui.md(f'<div class="ma-card" style="margin-bottom:8px">{ui.esc(r.update_text)}'
                          f'<div class="ma-section-sub" style="margin:6px 0 0">Source: {ui.esc(r.source or "n/a")}</div></div>')
                else:
                    ui.md(f'<div class="ma-note">Same update as the claim <code>{ui.esc(r.same_as)}</code>.</div>')

        if os.environ.get("EL_DISABLE_ASK") != "1":  # the online version has no model
            ask_box(ctx, code, name, cl)
