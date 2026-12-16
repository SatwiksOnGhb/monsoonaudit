"""District Explorer: one district in detail. Freshness with its confidence and coverage, verdict counts, rainfall history, claims."""
from __future__ import annotations

import os
import re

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


def _simple_rain_chart(series: pd.DataFrame, summ: dict, height=300):
    """District Explorer only: one bar per year, the two averages as labelled lines, dry years in red.
    (rainfall_chart above is left as it is: the Rainfall page uses it.)"""
    d = series.copy()
    d["x2"] = d["year"] + 0.8
    d["Period"] = d["year"].apply(lambda y: "1981-2010" if y <= OLD_X[1] else "2011-2025")
    d.loc[d["year"].isin(summ["deficient_years"]), "Period"] = "Dry year"
    dom, rng = ["1981-2010", "2011-2025"], ["#A9BCC7", ui.TEAL]
    if (d["Period"] == "Dry year").any():
        dom, rng = dom + ["Dry year"], rng + [ui.RED]
    bars = alt.Chart(d).mark_bar(cornerRadiusTopLeft=1.5, cornerRadiusTopRight=1.5).encode(
        x=alt.X("year:Q", title=None, axis=alt.Axis(format="d", tickMinStep=5), scale=alt.Scale(nice=False, domain=[OLD_X[0], RECENT_X[1] + 1])),
        x2="x2:Q",
        y=alt.Y("jjas_mm:Q", title="Rain, June-September (mm)", scale=alt.Scale(zero=True)), y2=alt.datum(0),
        color=alt.Color("Period:N", title=None, scale=alt.Scale(domain=dom, range=rng), legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("year:Q", title="Year", format="d"), alt.Tooltip("jjas_mm:Q", title="Rain (mm)", format=",.0f")])
    layers = [bars]
    lines = []
    if summ["old_mean"] is not None:
        lines.append({"x": OLD_X[0], "x2": OLD_X[1] + 1, "y": summ["old_mean"], "t": f"average {summ['old_mean']:,.0f} mm"})
    if summ["recent_mean"] is not None:
        lines.append({"x": RECENT_X[0], "x2": RECENT_X[1] + 1, "y": summ["recent_mean"], "t": f"average {summ['recent_mean']:,.0f} mm"})
    if lines:
        L = pd.DataFrame(lines)
        layers.append(alt.Chart(L).mark_rule(color=ui.NAVY, strokeWidth=3).encode(x="x:Q", x2="x2:Q", y="y:Q"))
        layers.append(alt.Chart(L).mark_text(align="left", dx=2, dy=-9, fontSize=12.5, fontWeight="bold", color=ui.NAVY,
                                             stroke="white", strokeWidth=3).encode(x="x:Q", y="y:Q", text="t:N"))
        layers.append(alt.Chart(L).mark_text(align="left", dx=2, dy=-9, fontSize=12.5, fontWeight="bold", color=ui.NAVY)
                      .encode(x="x:Q", y="y:Q", text="t:N"))
    return alt.layer(*layers).properties(height=height)


def claims_for(ctx, code) -> pd.DataFrame:
    a = ctx.store.audit_rows(ctx.run_id)
    a = a[(a["census_code_2011"] == code) & a["label"].notna()].copy()
    a["Claim"] = a.apply(lambda r: r["statement"] + (f"  [{r['crop_variant']}]" if r["crop_variant"] else ""), axis=1)
    return a


EXAMPLES = ["Which claims in this district are contradicted, and why?", "Has rainfall fallen compared with the old average?",
            "Which claims could not be checked, and what is missing?"]


def ask_box(ctx, code, name, cl):
    """Question box: the model answers only from this district's audit data; numbers in the answer are checked against that data."""
    ui.section("Ask about this district", "Answers use only this district's audit data. An answer can take up to a minute. Numbers it quotes are checked against the data.")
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
        with st.spinner("Thinking... this can take up to a minute."):
            try:
                res = ask.ask(q, text, ask.get_llm())
            except Exception as e:  # never show a traceback during a demo
                res = {"error": f"The AI model could not answer ({type(e).__name__}). Locally: is Ollama running? Online: is the API key set?",
                       "answer": "", "unmatched": []}
        res["ids"], res["q"] = ids, q
        st.session_state[key] = res
    res = st.session_state.get(key)
    if not res:
        return
    if res["error"]:
        ui.note(ui.esc(res["error"]), "warn")
        return
    # the model refers to claims as [c1], [c2]...: show the claim's own words instead, so the answer reads on its own
    shown = ui.esc(res["answer"])
    text_of = dict(zip(cl["claim_id"], cl["statement"])) if "statement" in cl else {}
    for cid, claim_id in sorted(res.get("ids", {}).items(), key=lambda kv: -len(kv[0])):
        t = _plain(str(text_of.get(claim_id, "")))
        if t:
            t = t if len(t) <= 70 else t[:67].rstrip() + "…"
            shown = shown.replace(f"[{cid}]", f'<i>(“{ui.esc(t)}”)</i>')
    shown = shown.replace("\n", "<br>")
    ui.md(f'<div class="ma-card"><div class="ma-section-sub" style="margin:0 0 6px">Question: {ui.esc(res["q"])}</div>{shown}</div>')
    if res["unmatched"]:
        ui.note("Not in the audit data, so do not trust: " + ui.esc(", ".join(f"{x:g}" for x in res["unmatched"])), "warn")
    used = ask.cited_ids(res["answer"], res["ids"])
    if used:  # show plan pages, not internal claim ids
        pages = sorted({i(p) for p in cl[cl["claim_id"].isin(used)]["page"] if f(p) is not None})
        st.caption("Claims used: " + (", ".join(f"page {p}" for p in pages) if pages else f"{len(used)} claims") + " of the plan")


def _render_old(ctx):
    """The previous District Explorer layout, kept unused so any part can be brought back."""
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


# ====================================================================================================================
# Simplified District Explorer (Dec 2026): one district in three steps, in plain words.
# ====================================================================================================================
TYPE_NAMES = {"rainfall_normal": "Normal rainfall", "monsoon_onset": "Monsoon start date", "monsoon_cessation": "Monsoon end date",
              "crop_area": "Crop area", "crop_production": "Crop output", "sowing_window": "Sowing dates",
              "contingency_crop_change": "Late-monsoon crop advice", "contingency_measure": "General advice",
              "hazard_proneness": "Drought / flood risk"}
PLAIN = {"supported": ("✓", "Still holds", ui.GREEN), "contradicted": ("✕", "Out of date", ui.RED),
         "not_enough_evidence": ("?", "Can't tell from data", ui.AMBER)}
_TAG = re.compile(r"\s*\[c\d+\](\[c\d+\])*")

GLOSSARY = (
    '<div class="ma-card" style="font-size:13.5px;line-height:1.6">'
    '<b>What the words mean</b><br>'
    f'<b style="color:{ui.GREEN}">✓ Still holds</b>: what the plan says matches the 2011-2025 data (for example, a crop it calls major is still widely grown).<br>'
    f'<b style="color:{ui.RED}">✕ Out of date</b>: the 2011-2025 data now disagrees (for example, a crop\'s area fell by more than half, '
    'or a rainfall figure is off by 20% or more).<br>'
    f'<b style="color:{ui.AMBER}">? Can\'t tell from data</b>: the data cannot settle it either way (mostly "if the monsoon is late, sow crop X" advice).<br>'
    '<b>How sure</b>: high, medium or low, from how many claims ended as "can\'t tell" (under 20%, up to 40%, more than 40%).<br>'
    '<b>Claim</b>: one factual sentence taken from the plan PDF. A claim that names several crops is checked once per crop.</div>')


def _summary_card(row) -> str:
    s, c, n = i(row["supported"]), i(row["contradicted"]), i(row["not_enough_evidence"])
    d, tot = calc.decided(s, c), s + c + n
    fr = f(row["freshness_score"])
    conf = row["confidence"] if isinstance(row["confidence"], str) else None
    val = f"{fr:.0f}%" if fr is not None else '<span style="color:#6B7F8C">Too few to say</span>'
    sub = (f"{s} of the {d} claims the data could settle still hold." if fr is not None
           else f"Only {d} claims could be settled; at least {calc.MIN_DECIDED} are needed for a %.")
    sure = f'<div class="sub" style="margin-top:6px">How sure: <b>{ui.esc(conf)}</b> ({n} of {tot} can\'t tell)</div>' if conf else ""
    bar = ui.stacked_bar([(PLAIN[k][1], v, PLAIN[k][2]) for k, v in (("supported", s), ("contradicted", c), ("not_enough_evidence", n))])
    return (f'<div class="ma-metric t-teal"><div class="lab">Plan still holds</div><div class="val">{val}</div>{ui.gauge(fr)}'
            f'<div class="sub">{sub}</div>{sure}</div><div style="height:8px"></div>{bar}')


def _claims_detail(ctx, code):
    """This district's verdicts with their explanation (None when the data layer has no such function)."""
    get = getattr(ctx.store, "claims", None)
    cl = get(ctx.run_id, int(code)) if get else None
    return cl if cl is not None and not cl.empty and "explanation" in cl else None


def _by_kind(cl, label, top=4) -> str:
    """'12 rainfall figures, 20 crop areas…' for one result label."""
    k = cl[cl["label"] == label]["claim_type"].map(lambda t: TYPE_NAMES.get(t, t)).value_counts()
    if k.empty:
        return ""
    parts = [f"{name} {n}" for name, n in k.head(top).items()]
    if len(k) > top:
        parts.append(f"Other {int(k.iloc[top:].sum())}")
    return " · ".join(parts)


def _state_share(dt) -> float | None:
    run = dt[dt["in_run"]]
    s_, c_ = run["supported"].fillna(0).astype(float).sum(), run["contradicted"].fillna(0).astype(float).sum()
    return calc.share(s_, s_ + c_)


def _fix_only(t) -> str:
    """The draft repeats the claim and the data; keep just the 'Suggested update: …' part when it is there."""
    t = str(t or "")
    k = t.find("Suggested update:")
    return t[k + len("Suggested update:"):].strip() if k >= 0 else t


def _takeaway(text: str) -> None:
    ui.md(f'<div style="font-size:16px;font-weight:600;margin:2px 0 10px">{text}</div>')


def _fixes(ctx, code) -> dict:
    """claim_id -> suggested update text (follows 'same as' links)."""
    dr = ctx.store.drafts(ctx.run_id, code)
    if dr is None or dr.empty:
        return {}
    ok = lambda t: isinstance(t, str) and t.strip() and t.strip().lower() != "nan"
    txt = {r.claim_id: r.update_text for r in dr.itertuples() if ok(r.update_text)}
    out = {}
    for r in dr.itertuples():
        t = r.update_text if ok(r.update_text) else txt.get(r.same_as)
        if t and r.claim_id not in out:
            out[r.claim_id] = t
    return out


_DOY = re.compile(r"(?:day of year\s+(\d{1,3})(?:\.0)?)|(?:(\d{1,3})(?:\.0)?\s*\(day of year\))")
_WIN = re.compile(r"\b(\d{2,3})\s*(?:to|–|-)\s*(\d{2,3})\b")
_WORDS = [("the top_crops list", "the top crops"), ("top_crops list", "top crops"), ("top_crops ranking", "top crops"), ("top_crops", "top crops"),
          ("'000 ha", " thousand hectares"), ("recent_mean_ha", "recent area"), ("change_pct", "change"),
          ("drought_shift", "late-monsoon change"), ("shift_pp", "change"), ("recent window", "recent years")]


def _date(n) -> str:
    import datetime as _dt
    n = int(n)
    if not 1 <= n <= 366:
        return str(n)
    d = _dt.date(2021, 1, 1) + _dt.timedelta(days=n - 1)
    return f"{d.day} {d.strftime('%B')}"


def _plain(t: str) -> str:
    """Make the AI's wording readable: day-of-year numbers become dates, internal names become words."""
    t = str(t or "")
    for a, b in _WORDS:
        t = t.replace(a, b)
    had_doy = "day of year" in t
    t = _DOY.sub(lambda m: _date(m.group(1) or m.group(2)), t)
    if had_doy or "sowing window" in t:  # '... window of 189 to 219' means days of the year here
        t = _WIN.sub(lambda m: f"{_date(m.group(1))} to {_date(m.group(2))}"
                     if 60 <= int(m.group(1)) <= 366 and 60 <= int(m.group(2)) <= 366 else m.group(0), t)
    t = re.sub(r"\b\d{2}-\d{2} \((\d{1,2} [A-Z][a-z]+)\)", r"\1", t)        # '02-06 (2 June)' -> '2 June'
    t = re.sub(r"in the top crops,? which is below 10th", "among crops, outside the top 10", t)
    t = re.sub(r"\(\s*\)", "", t)
    return re.sub(r"\s{2,}", " ", t).replace(" ,", ",").strip()


def _first(t: str) -> str:
    """First sentence only, so each card stays short."""
    t = str(t or "").strip()
    m = re.search(r"(?<=[a-z0-9%)\]])\.\s+(?=[A-Z])", t)
    return (t[:m.start() + 1] if m else t).strip()


def _out_of_date(ctx, code, limit=3):
    """The out-of-date claims as 'plan says / data shows / suggested update' cards."""
    cl = _claims_detail(ctx, code)
    if cl is None:
        return
    fixes = _fixes(ctx, code)
    bad = cl[cl["label"] == "contradicted"].copy()
    if bad.empty:
        ui.note("Nothing in this plan was found out of date.")
        return
    order = {"rainfall_normal": 0, "monsoon_onset": 1, "sowing_window": 2, "crop_area": 3}
    bad["_o"] = bad["claim_type"].map(order).fillna(9)
    bad["_days"] = bad["statement"].str.contains("rainy days", case=False)        # rainfall amounts before rainy-day counts
    bad = bad.sort_values(["_o", "_days", "page"])
    bad["_k"] = bad.groupby("claim_type").cumcount()                                 # mix the kinds: one of each first
    bad = bad.sort_values(["_k", "_o", "_days", "page"])

    def card(r):
        why = _plain(_first(_TAG.sub("", str(r["explanation"] or ""))))
        crop = f" [{ui.esc(r['crop_variant'])}]" if isinstance(r.get("crop_variant"), str) and r["crop_variant"] else ""
        pg = f' <span style="color:#6B7F8C">(page {i(r["page"])})</span>' if f(r["page"]) is not None else ""
        return ('<div class="ma-card" style="margin-bottom:8px">'
                f'<div class="ma-section-sub" style="margin:0 0 4px;font-size:11px;letter-spacing:.06em;text-transform:uppercase">'
                f'{ui.esc(TYPE_NAMES.get(r["claim_type"], r["claim_type"]))}</div>'
                f'<div style="margin-bottom:4px"><b>Plan:</b> “{ui.esc(_plain(r["statement"]))}”{crop}{pg}</div>'
                f'<div><b>Data now:</b> {ui.esc(why)}</div>'
                + (f'<div style="margin-top:4px"><b>Fix:</b> {ui.esc(_plain(_first(_fix_only(fixes.get(r["claim_id"])))))} '
                   f'<span style="color:#6B7F8C">(AI suggestion)</span></div>'
                   if fixes.get(r["claim_id"]) else "") + '</div>')

    for _, r in bad.head(limit).iterrows():
        ui.md(card(r))
    if len(bad) > limit:
        with st.expander(f"Show the other {len(bad) - limit}"):
            for _, r in bad.iloc[limit:].iterrows():  # the first ones are already shown above
                ui.md(card(r))


def render(ctx):
    st_ = ctx.store
    dt = ctx.dtable
    opts = district_options(dt)
    ui.header("District Explorer", "One district's plan, in three steps: how current it is, how the rain has changed, and what needs updating.")
    c1, c2, c3 = st.columns([2, 1, 1])
    code = ui.district_select(opts, key="de_pick", label="District", container=c1)
    row = dt[dt["census_code_2011"] == code].iloc[0]
    with c2:
        st.write("")
        plan_link_button(st_, code, "Open the plan PDF")
    with c3:
        st.write("")
        st.button("See every claim", on_click=ui.goto, args=("Plan Audit", code, code), **ui.STRETCH, key="de_go_audit")
    with st.expander("What do Still holds, Out of date and Can't tell mean?"):
        ui.md(GLOSSARY)

    in_run = bool(row["in_run"])
    name = str(row["district_name"])

    # ① how current
    ui.section(f"1. How current is {name}'s plan?")
    if not in_run:
        ui.note("This district is not in the selected run yet, so it has no results. The rainfall history below does not depend on the run.", "warn")
    else:
        fr = f(row["freshness_score"])
        avg = _state_share(dt)
        if fr is not None:
            share_words = ("almost all" if fr >= 90 else "most" if fr >= 70 else "about two-thirds" if fr >= 60
                           else "about half" if fr >= 40 else "less than half")
            cmp = ""
            if avg is not None:
                cmp = (" That is about the Karnataka average" if abs(fr - avg) < 5 else
                       (" That is better than" if fr > avg else " That is worse than") + " the Karnataka average") + f" ({avg:.0f}%)."
            _takeaway(f"{share_words.capitalize()} of what {ui.esc(name)}'s plan says still holds ({fr:.0f}%).{cmp}")
        ui.md(_summary_card(row))
        cl_d = _claims_detail(ctx, code)
        if cl_d is not None and i(row["not_enough_evidence"]):
            kinds = _by_kind(cl_d, "not_enough_evidence")
            if kinds:
                st.caption(f"Why {i(row['not_enough_evidence'])} can't tell: {kinds}. The data cannot settle these either way.")

    # ② rainfall
    ui.section("2. Has the rain changed since the plan was written?",
               "Each bar is one year's total monsoon rain (June to September). Grey bars: 1981-2010, the years the plan was based on. "
               "Green bars: 2011-2025, after the plan. The dark line over each group is its average. "
               "If the green line sits higher, the monsoon now brings more rain than the plan assumes; if lower, less. "
               "A red bar is a dry year: under 80% of the old average.")
    rain = st_.rainfall(name)
    rain = rain if rain is not None else pd.DataFrame(columns=["year", "jjas_mm"])
    if rain.empty:
        ui.unavailable("rainfall series", f"No June-September series was found for {ui.esc(name)}.", "daily rainfall loaded for this district (<code>db/load.py --p1</code>)")
    else:
        summ = calc.rainfall_summary(rain)
        ch0 = summ["change_pct"]
        if ch0 is not None:
            _takeaway(f"{ui.esc(name)}'s monsoon now brings about the same rain as the plan assumes ({ch0:+.0f}%)." if abs(ch0) < 5 else
                      f"{ui.esc(name)}'s monsoon is now {abs(ch0):.0f}% {'wetter' if ch0 > 0 else 'drier'} than the plan assumes "
                      f"({summ['old_mean']:,.0f} mm → {summ['recent_mean']:,.0f} mm a season).")
        ui.show_chart(_simple_rain_chart(rain, summ))
        if summ is not None:  # the averages and change are already in the takeaway line and on the graph
            dfy = ", ".join(str(y) for y in summ["deficient_years"])
            st.caption(f"Dry years since 2011: {dfy}" if dfy else "No dry years since 2011.")
        if summ["n_old"] < 10 or summ["n_recent"] < 5:
            ui.note(f"Short series: {summ['n_old']} old and {summ['n_recent']} recent years, so treat the change with care.", "warn")

    # ③ what is out of date
    if in_run:
        ui.section("3. What in this plan is out of date?")
        cl_d = _claims_detail(ctx, code)
        if cl_d is not None and i(row["contradicted"]):
            _takeaway(f"{i(row['contradicted'])} lines need updating: {_by_kind(cl_d, 'contradicted')}.")
        _out_of_date(ctx, code)

        cl = claims_for(ctx, code)
        with st.expander(f"See all {len(cl)} checked claims"):
            if cl.empty:
                st.caption("No checked claims for this district in this run.")
            else:
                tab = pd.DataFrame({"Result": cl["label"].map(lambda k: " ".join(PLAIN.get(k, ("", k, ""))[:2])),
                                    "Type": cl["claim_type"].map(lambda t: TYPE_NAMES.get(t, t)), "Claim": cl["Claim"], "Page": cl["page"]})
                ui.show_df(tab)

        # separate 'Suggested updates' list removed: each fix now sits in its out-of-date card above

        if os.environ.get("EL_DISABLE_ASK") != "1":  # the online version has no model
            with st.expander("Ask a question about this district (AI answers from this district's data)"):
                ask_box(ctx, code, name, cl)
