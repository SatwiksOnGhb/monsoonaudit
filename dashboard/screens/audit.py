"""Plan Audit: every claim taken from a plan, its verdict, and the full trail behind that verdict (evidence, rule check, Judge, Verifier)."""
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

import calc
import ui
from screens.district import plan_link_button, plan_url
from screens.shared import district_options, f, i

CHECK_LABELS = {"checkable": "Checkable", "nee_by_rule": "Not enough evidence by rule", "not_checkable": "Not checkable"}
CHECK_EXPLAIN = {
    "checkable": "A rule can compare this claim with rainfall or crop data.",
    "nee_by_rule": "A rule applies, but the data cannot settle it, so the answer is fixed as not enough evidence.",
    "not_checkable": "No rule applies to this kind of claim, so it was not sent to the agents and has no verdict.",
}
VERDICT_FILTER = ["supported", "contradicted", "not_enough_evidence", "none"]
RULE_TEXT = {  # contracts/decision_rules.md, v2
    "rainfall_normal": "Plan figure within 20% of the 1981-2010 mean, and the recent change is under 10% or not significant.",
    "onset_normal": "Plan onset within 14 days of the 1981-2010 median onset.",
    "normal_crop": "Crop is in the top 5 of the recent window and its area has not fallen by 50% or more (contradicted: below the 10th percentile or a fall of 50% or more).",
    "sowing_window": "Kharif only: recent median onset within 7 days of the plan's window. Rabi and Summer windows get not enough evidence.",
    "recommended_action": "Checked against the rule for the action it refers to.",
}
VERIFIER_NOTE = {
    "passed": "Verifier passed: it found no problem in how the Judge used the evidence. This is a consistency check, not proof that the label is right.",
    "disputed": "Verifier disputed: the Judge's label and the code rule check disagree.",
    "skipped": "Verifier skipped: it did not review this verdict.",
}


def _sig(*parts) -> str:
    return hashlib.md5(repr(parts).encode()).hexdigest()[:10]


def filters(ctx, a: pd.DataFrame, dt: pd.DataFrame):
    """The filter row. Returns the filtered frame and a signature of the filter values (used to reset the row selection)."""
    opts = {0: "All districts", **district_options(dt)}
    r1 = st.columns([1.4, 1.3, 1.2, 1.7])
    code = ui.district_select(opts, key="au_pick", label="District", state_key="audit_code", container=r1[0])
    types = sorted(a["claim_type"].dropna().unique())
    ctype = r1[1].multiselect("Claim type", types, placeholder="All types", key="au_type")
    crops = sorted({c for c in pd.concat([a["crop_variant"], a["crop"]]).dropna().unique() if c})
    crop = r1[2].selectbox("Crop", ["All crops"] + crops, key="au_crop")
    verdicts = r1[3].multiselect("Verdict", VERDICT_FILTER, default=VERDICT_FILTER, key="au_verdict",
                                 format_func=lambda k: ui.verdict_text(k if k != "none" else None))
    r2 = st.columns([1.7, 1.7, 1.2])
    checks = r2[0].multiselect("Check status", list(CHECK_LABELS), default=list(CHECK_LABELS), format_func=CHECK_LABELS.get, key="au_check")
    text = r2[1].text_input("Search the claim text", placeholder="for example sowing, groundnut, onset", key="au_text")
    with r2[2]:
        st.write("")
        disputed = st.toggle("Only verdicts the Verifier disputed", key="au_disputed")

    m = pd.Series(True, index=a.index)
    if code:
        m &= a["census_code_2011"] == code
    if ctype:
        m &= a["claim_type"].isin(ctype)
    if crop != "All crops":
        m &= (a["crop_variant"] == crop) | (a["crop"] == crop)
    m &= a["verdict_key"].isin(verdicts)
    m &= a["claim_check_status"].isin(checks) | a["claim_check_status"].isna()
    if text.strip():
        t = text.strip().lower()
        m &= a["statement"].str.lower().str.contains(t, regex=False, na=False) | a["claim_id"].str.lower().str.contains(t, regex=False, na=False)
    if disputed:
        m &= a["verifier"] == "disputed"
    return a[m], _sig(code, ctype, crop, verdicts, checks, text, disputed, ctx.run_id)


def evidence_view(store, verdict_id, cited: set):
    ev = store.evidence_trail(verdict_id)
    if ev is None or ev.empty:
        st.caption("No tool calls are stored for this verdict.")
        return
    tab = pd.DataFrame({"Call": ev["call_id"], "Tool": ev["tool"], "Source": ev["source"], "Units": ev["units"],
                        "Years": ev["years"].map(lambda y: ui.short_json(ui.parse_json(y), 40)),
                        "Value": ev["value"].map(lambda v: ui.short_json(ui.parse_json(v), 90)),
                        "Cited by Judge": ev["call_id"].map(lambda c: "yes" if c in cited else "")})
    ui.show_df(tab, height=min(36 * (len(tab) + 1) + 4, 300))
    st.caption("Source and units are exactly as stored with each tool call. Open a call below for its full arguments and value.")
    for r in ev.itertuples():
        with st.expander(f"{r.call_id or 'call'} · {r.tool or 'tool'}" + ("  · cited" if r.call_id in cited else "")):
            a1, a2 = st.columns(2)
            a1.caption("Arguments")
            a1.json(ui.parse_json(r.args) if r.args else {}, expanded=False)
            a2.caption("Value returned" + (f" ({r.units})" if r.units else ""))
            a2.json(ui.parse_json(r.value) if r.value else {}, expanded=False)
            if r.years:
                st.caption(f"Years: {ui.short_json(ui.parse_json(r.years), 200)}")
            if r.auto:
                st.caption("Collected automatically (not requested by the Judge).")


def rule_view(row, detail):
    rule_type = row["rule_type"]
    ui.md(f'<div class="ma-card"><h4>Rule applied</h4><div class="ma-kv"><div class="k">Rule type</div><div class="v">{ui.esc(rule_type or "none")}</div>'
          f'<div class="k">What it tests</div><div class="v" style="text-align:left;font-weight:450">'
          f'{ui.esc(RULE_TEXT.get(str(rule_type), "See contracts/decision_rules.md for the exact thresholds."))}</div></div></div>')
    raw = ui.parse_json(detail.get("rule_checks")) if detail is not None else None
    st.write("")
    if not raw or not isinstance(raw, list):
        st.caption("No rule check is stored for this verdict.")
        return
    rows = []
    for rc in raw:
        j, ru = rc.get("judge"), rc.get("rules")
        why = rc.get("why") or rc.get("rule_reasons") or rc.get("judge_reason")
        rows.append({"Round": rc.get("round"), "Judge label": ui.verdict_text(j) if j in ui.VERDICTS else j,
                     "Rule label": ui.verdict_text(ru) if ru in ui.VERDICTS else ru,
                     "Agree": "yes" if j == ru else "no", "Why": ui.short_json(why, 220) if why is not None else ""})
    ui.show_df(pd.DataFrame(rows))
    st.caption("Per round, the label the Judge gave and the label the code rule gives from the same evidence. A mismatch sends the claim back for another round "
               "or, at the end, to the Verifier as disputed.")


def trail(row, detail, ev, cited):
    """Claim extracted, evidence collected, Judge, Verifier, final outcome."""
    steps = []
    meta = [f"page {i(row['page'])}" if pd.notna(row["page"]) else None, row["claim_type"], f"rule {row['rule_type']}" if row["rule_type"] else None]
    steps.append(("1. Claim extracted", ui.esc(" · ".join(m for m in meta if m)) + ("<br>" + ui.esc(CHECK_EXPLAIN.get(row["claim_check_status"], "")) if row["claim_check_status"] else ""), ui.TEAL))
    if pd.isna(row["verdict_id"]):
        steps.append(("2. Not sent to the agents", "This claim has no verdict in the selected run.", ui.SLATE))
        steps.append(("Final outcome", ui.verdict_pill(None), ui.SLATE))
        ui.steps(steps)
        return
    n = i(row["n_evidence"])
    tools = ev["tool"].value_counts().to_dict() if ev is not None and not ev.empty else {}
    steps.append(("2. Evidence collected", (f"{n} tool call{'s' if n != 1 else ''}: " + ui.esc(", ".join(f"{t} ×{c}" if c > 1 else t for t, c in tools.items()))) if n else "No tool calls stored.", ui.TEAL))
    label = row["label"]
    color = ui.VERDICTS.get(label, ui.NO_VERDICT)[2]
    rc = ui.parse_json(detail.get("rule_checks")) if detail is not None else None
    rc_txt = ""
    if isinstance(rc, list) and rc:
        last = rc[-1]
        rc_txt = f"<br>Code rule check, last round: rule says {ui.esc(last.get('rules'))}, Judge said {ui.esc(last.get('judge'))}."
    steps.append(("3. Judge", f"Label {ui.verdict_pill(label)} after {i(row['rounds'])} round{'s' if i(row['rounds']) != 1 else ''}"
                  + (f", reason: {ui.esc(row['reason'])}" if isinstance(row["reason"], str) else "") + rc_txt, color))
    v = row["verifier"] if isinstance(row["verifier"], str) else "n/a"
    vcol = {"passed": ui.GREEN, "disputed": ui.AMBER}.get(v, ui.SLATE)
    steps.append(("4. Verifier", ui.esc(VERIFIER_NOTE.get(v, f"Verifier status: {v}")), vcol))
    final = ui.verdict_pill(label)
    if v == "disputed" and isinstance(row["rule_label_final"], str) and row["rule_label_final"] != label:
        final += f' &nbsp;(with the code rule as final word it would be {ui.verdict_pill(row["rule_label_final"])})'
    steps.append(("5. Final outcome", final, color))
    ui.steps(steps)


def detail_panel(ctx, row, dt):
    st_ = ctx.store
    code = int(row["census_code_2011"])
    has_v = pd.notna(row["verdict_id"])
    label = row["label"] if has_v else None
    ui.md(ui.verdict_pill(label) + (f' &nbsp;<span class="ma-chip">Verifier: {ui.esc(row["verifier"])}</span>' if has_v and isinstance(row["verifier"], str) else ""))
    crop = f" [{ui.esc(row['crop_variant'])}]" if row["crop_variant"] else ""
    ui.md(f'<div class="ma-claim">{ui.esc(row["statement"])}{crop}</div>')
    name = dt.loc[dt["census_code_2011"] == code, "district_name"]
    ui.chips(str(name.iloc[0]) if len(name) else None, row["crop"] if isinstance(row["crop"], str) else None, row["season"] if isinstance(row["season"], str) else None,
             f"Page {i(row['page'])}" if pd.notna(row["page"]) else None, row["claim_type"], CHECK_LABELS.get(row["claim_check_status"], row["claim_check_status"]))
    url = plan_url(st_, code)
    if url:
        pg = f"#page={i(row['page'])}" if pd.notna(row["page"]) else ""
        st.link_button(f"Open plan PDF{' at page ' + str(i(row['page'])) if pg else ''}", url + pg)
        st.caption("Official plan PDF. The page is the one recorded when the claim was extracted; a viewer may number pages slightly differently.")

    detail, ev, cited = None, None, set()
    if has_v:
        d = st_.verdict_detail(int(row["verdict_id"]))
        detail = d.iloc[0].to_dict() if d is not None and not d.empty else {}
        ev = st_.evidence_trail(int(row["verdict_id"]))
        cj = ui.parse_json(detail.get("cited_call_ids"))
        cited = set(cj) if isinstance(cj, list) else set()
        ui.md(f'<div class="ma-section" style="font-size:14px;margin:12px 0 4px">Judge explanation</div><div class="ma-expl">{ui.esc(detail.get("explanation") or "No explanation stored.")}</div>')
        if row["reason"]:
            st.caption(f"Reason code: {row['reason']}" + {"plan_figure": " (the plan's own figure was compared with the data)",
                                                         "recent_data": " (the recent data was compared with the baseline)"}.get(row["reason"], ""))
        v = row["verifier"]
        if v == "disputed":
            alt = row["rule_label_final"] if isinstance(row["rule_label_final"], str) else None
            msg = VERIFIER_NOTE["disputed"] + f" The run keeps the Judge's label ({ui.verdict_text(label)})."
            if alt:
                msg += f" With the code rule check as the final word it would be {ui.verdict_text(alt)}."
            ui.note(ui.esc(msg), "warn")
        elif isinstance(v, str):
            ui.note(ui.esc(VERIFIER_NOTE.get(v, f"Verifier status: {v}")))
        je = ui.parse_json(detail.get("judge_errors"))
        if isinstance(je, list) and je:
            ui.note(f"The Judge's output had {len(je)} format error{'s' if len(je) != 1 else ''} in earlier rounds before a valid answer.", "warn")
    else:
        ui.note(ui.esc(f"No verdict. {CHECK_EXPLAIN.get(row['claim_check_status'], 'This claim was not checked in the selected run.')}"), "warn")

    t1, t2, t3 = st.tabs([f"Evidence ({i(row['n_evidence']) if has_v else 0})", "Rule vs Judge", "Audit trail"])
    with t1:
        if has_v:
            evidence_view(st_, int(row["verdict_id"]), cited)
        else:
            st.caption("No evidence: the claim has no verdict.")
    with t2:
        if has_v:
            rule_view(row, detail)
        else:
            st.caption("No rule check: the claim has no verdict.")
    with t3:
        trail(row, detail, ev, cited)


def render(ctx):
    st_ = ctx.store
    dt = ctx.dtable
    ui.header("Plan Audit", "Every claim taken from a plan, with its verdict and the evidence behind it. Pick a row to see why it got that verdict.")
    a = st_.audit_rows(ctx.run_id)
    if a is None or a.empty:
        ui.unavailable("claims", "No claims are loaded for Karnataka.", "<code>python db/load.py --claims data/processed</code>")
        return
    a = a.copy()
    a["verdict_key"] = a["label"].fillna("none")
    a["Claim"] = a.apply(lambda r: r["statement"] + (f"  [{r['crop_variant']}]" if r["crop_variant"] else ""), axis=1)
    names = dict(zip(dt["census_code_2011"], dt["district_name"]))
    a["District"] = a["census_code_2011"].map(names).fillna(a["claim_district"])

    flt, sig = filters(ctx, a, dt)
    n_verdict = int(flt["verdict_id"].notna().sum())
    ui.md(f'<div class="ma-section-sub" style="margin-top:6px"><b>{flt["claim_id"].nunique():,}</b> of {a["claim_id"].nunique():,} claims match. The table has {len(flt):,} rows (a claim naming several crops has one row per crop); {n_verdict:,} rows have a verdict in this run.</div>')
    if flt.empty:
        ui.note("No claims match these filters. Clear a filter to see more.", "warn")
        return

    left, right = st.columns([1.05, 1.25], gap="large")
    with left:
        tab = pd.DataFrame({"Verdict": flt["label"].map(lambda l: ui.verdict_text(l if isinstance(l, str) else None)),
                            "District": flt["District"], "Claim": flt["Claim"], "Type": flt["claim_type"], "Page": flt["page"]})
        pos = ui.select_rows(tab.reset_index(drop=True), key=f"au_tbl_{sig}",
                             column_config={"Claim": st.column_config.TextColumn(width="large")})
        st.caption("Click a row to open it. The first match is shown until you do.")
    pos = 0 if pos is None or pos >= len(flt) else pos
    row = flt.iloc[pos]
    with right:
        detail_panel(ctx, row, dt)
