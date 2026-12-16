"""Plan Audit: every claim taken from a plan, its verdict, and the full trail behind that verdict (evidence, rule check, Judge, Verifier)."""
from __future__ import annotations

import hashlib
import re

import pandas as pd
import streamlit as st

import calc
import ui
from screens.district import plan_link_button, plan_url
from screens.district import PLAIN, TYPE_NAMES, _first, _fix_only, _fixes, _plain, _date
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


def _render_old(ctx):
    """The previous Plan Audit layout, kept unused so any part can be brought back."""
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


# ====================================================================================================================
# Simplified Plan Audit (Dec 2026): pick a line from a plan, see in plain words what the data says about it.
# The technical trail (evidence, rule vs Judge, audit trail) is kept in one closed box.
# ====================================================================================================================
RESULT_OPTS = {"contradicted": "✕ Out of date", "supported": "✓ Still holds", "not_enough_evidence": "? Can't tell", "all": "All"}
WHY_PLAIN = {"recent_data": "Things have changed since the plan was written.",
             "plan_figure": "The plan's number was already off when it was written (compared with 1981-2010 data)."}
HOW_PLAIN = {
    "rainfall_normal": "The plan's figure should be within 20% of the 1981-2010 average, and rain since 2011 should not have "
                       "moved by 10% or more (unless that move could be chance).",
    "onset_normal": "The plan's monsoon start should be within 14 days of the usual 1981-2010 start.",
    "normal_crop": "A crop the plan calls major should still be in the district's top 10 crops, and its area should not have halved.",
    "sowing_window": "For Kharif crops, the monsoon now usually starts within 7 days of the plan's sowing window. "
                     "Rabi and summer windows cannot be checked with rain data.",
    "recommended_action": "The crop the plan recommends for a late monsoon should still be grown and do better in late years. "
                          "Usually the data cannot tell.",
}
MEASURE_NAMES = {"jjas_total": "June-Sep rain", "annual_total": "Yearly rain", "onset_day": "Monsoon start"}


def _measure_name(m: str) -> str:
    if not m:
        return "Value"
    if m in MEASURE_NAMES:
        return MEASURE_NAMES[m]
    t = m.replace("_total", " rain").replace("_", " ") if "rainy" in m else m.replace("_total", " rain").replace("_days", " rainy days").replace("_", " ")
    return t[:1].upper() + t[1:]


def _num(x, nd=1):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd)


def _is_clear(p) -> str:
    v = _num(p, 4)
    if v is None:
        return ""
    return "clear change" if v < 0.05 else "could be chance"


def _numbers(ctx, row, cited: set) -> pd.DataFrame | None:
    """The stored evidence as a small Then / Now / Change table. Rows that cannot be read are skipped, never guessed."""
    ev = ctx.store.evidence_trail(int(row["verdict_id"]))
    if ev is None or ev.empty:
        return None
    if cited:
        sub = ev[ev["call_id"].isin(cited)]
        ev = sub if not sub.empty else ev
    crop = str(row["crop_variant"] or row["crop"] or "").lower()
    rows, seen = [], set()
    for r in ev.itertuples():
        args, val = ui.parse_json(r.args) or {}, ui.parse_json(r.value)
        if not isinstance(val, dict) or not isinstance(args, dict):
            continue
        key = (r.tool, repr(sorted(args.items(), key=str)))
        if key in seen:
            continue
        seen.add(key)
        try:
            if r.tool == "compare_periods":
                m = str(args.get("measure", ""))
                old = val.get("old_mean", val.get("old_median"))
                new = val.get("recent_mean", val.get("recent_median"))
                ch = val.get("change")
                if m == "onset_day":
                    rows.append({"What": "Monsoon start (usual date)", "Then": _date(round(float(old))) if old is not None else "",
                                 "Now": _date(round(float(new))) if new is not None else "",
                                 "Change": f"{_num(ch, 0):+g} days" if _num(ch) is not None else "", "Real or chance?": _is_clear(val.get("p_adj", val.get("p_value")))})
                else:
                    unit = " days" if m.endswith("_days") else " mm"
                    rows.append({"What": _measure_name(m), "Then": f"{_num(old):g}{unit}" if _num(old) is not None else "",
                                 "Now": f"{_num(new):g}{unit}" if _num(new) is not None else "",
                                 "Change": (f"{_num(ch):+g}%" if _num(ch) is not None else ""),   # rain changes are stored in %
                                 "Real or chance?": _is_clear(val.get("p_adj", val.get("p_value")))})
            elif r.tool == "crop_area_change":
                old = val.get("old_mean_ha", val.get("baseline_mean_ha"))
                new = val.get("recent_mean_ha")
                ch = val.get("change_pct")
                th = lambda x: f"{float(x) / 1000:,.1f} thousand ha" if _num(x) is not None else ""
                rows.append({"What": f"{args.get('crop', 'Crop')} area", "Then": th(old), "Now": th(new),
                             "Change": f"{_num(ch, 0):+g}%" if _num(ch) is not None else "", "Real or chance?": ""})
            elif r.tool == "top_crops":
                rk = val.get("ranking") or []
                hit = next((x for x in rk if isinstance(x, dict) and crop and
                            (crop in str(x.get("crop", "")).lower() or str(x.get("crop", "")).lower() in crop)), None)
                yrs = f"{args.get('first_year', '')}-{args.get('last_year', '')}"
                if hit:  # crop names differ between plan and data (Greengram / Moong), so say nothing when no match is found
                    rows.append({"What": "Rank among the district's crops", "Then": "", "Now": f"{hit.get('rank')} (in {yrs})",
                                 "Change": "", "Real or chance?": ""})
            elif r.tool == "monsoon_onset" and val.get("median_doy") is not None:
                yrs = f"{args.get('first_year', '')}-{args.get('last_year', '')}"
                col = "Now" if str(args.get("first_year", "")) >= "2011" else "Then"
                rows.append({"What": f"Monsoon start (usual date, {yrs})", "Then": "", "Now": "", "Change": "", "Real or chance?": "",
                             col: _date(round(float(val["median_doy"])))})
        except (TypeError, ValueError, AttributeError):
            continue
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates()
    return df[[c for c in df.columns if (df[c] != "").any()]].head(5)


def _technical(ctx, row, dt):
    """Everything the old page showed, for reviewers: verifier, reason code, evidence, rule vs Judge, audit trail."""
    st_ = ctx.store
    detail, ev, cited = {}, None, set()
    if pd.notna(row["verdict_id"]):
        d = st_.verdict_detail(int(row["verdict_id"]))
        detail = d.iloc[0].to_dict() if d is not None and not d.empty else {}
        ev = st_.evidence_trail(int(row["verdict_id"]))
        cj = ui.parse_json(detail.get("cited_call_ids"))
        cited = set(cj) if isinstance(cj, list) else set()
        st.caption(f"Full AI explanation: {detail.get('explanation') or 'none stored'}")
        v = row["verifier"]
        if isinstance(v, str):
            st.caption(VERIFIER_NOTE.get(v, f"Verifier status: {v}"))
        if row["reason"]:
            st.caption(f"Reason code: {row['reason']}")
    t1, t2, t3 = st.tabs([f"Evidence ({i(row['n_evidence']) if pd.notna(row['verdict_id']) else 0})", "Rule vs AI judge", "Audit trail"])
    with t1:
        if pd.notna(row["verdict_id"]):
            evidence_view(st_, int(row["verdict_id"]), cited)
        else:
            st.caption("No evidence: this line was not checked.")
    with t2:
        if pd.notna(row["verdict_id"]):
            rule_view(row, detail)
        else:
            st.caption("No rule check: this line was not checked.")
    with t3:
        trail(row, detail, ev, cited)


def _detail(ctx, row, dt):
    st_ = ctx.store
    code = int(row["census_code_2011"])
    has_v = pd.notna(row["verdict_id"])
    label = row["label"] if has_v else None
    icon, word, color = PLAIN.get(label, ("–", "Not checked", ui.SLATE))
    ui.md(f'<div style="font-size:22px;font-weight:700;color:{color};margin-bottom:8px">{icon} {word}</div>')

    crop = f" [{ui.esc(row['crop_variant'])}]" if row["crop_variant"] else ""
    pg = i(row["page"]) if pd.notna(row["page"]) else None
    ui.md(f'<div class="ma-card"><div class="ma-section-sub" style="margin:0 0 4px">The plan says{f" (page {pg})" if pg else ""}</div>'
          f'<div style="font-size:16px">“{ui.esc(_plain(row["statement"]))}”{crop}</div></div>')
    url = plan_url(st_, code)
    if url:
        st.link_button(f"Open the plan PDF{f' at page {pg}' if pg else ''}", url + (f"#page={pg}" if pg else ""))

    if not has_v:
        ui.note("Not checked: this is general advice, which data cannot prove right or wrong.")
        return

    d = st_.verdict_detail(int(row["verdict_id"]))
    detail = d.iloc[0].to_dict() if d is not None and not d.empty else {}
    cj = ui.parse_json(detail.get("cited_call_ids"))
    cited = set(cj) if isinstance(cj, list) else set()
    expl = re.sub(r"\s*\[c\d+\](\[c\d+\])*", "", str(detail.get("explanation") or ""))

    ui.section("What the data shows")
    ui.md(f'<div style="font-size:15px">{ui.esc(_plain(_first(expl)) or "No explanation stored.")}</div>')
    nums = _numbers(ctx, row, cited)
    if nums is not None:
        st.write("")
        ui.show_df(nums)
        if "Real or chance?" in nums.columns:
            st.caption("Then: the years the plan was based on (for rain, 1981-2010). Now: recent years (for rain, 2011-2025). "
                       "Real or chance?: 'clear change' means a change this big would rarely happen by luck (p below 0.05).")
        else:
            st.caption("Then: the years the plan was based on. Now: recent years.")
    if label == "contradicted" and isinstance(row["reason"], str) and row["reason"] in WHY_PLAIN:
        ui.md(f'<div style="margin-top:8px"><b>Why:</b> {WHY_PLAIN[row["reason"]]}</div>')

    how = HOW_PLAIN.get(str(row["rule_type"])) if isinstance(row["rule_type"], str) else None
    if how:
        ui.md(f'<div style="margin-top:8px"><b>How we checked:</b> {how}</div>')

    if label == "contradicted":
        fix = _fixes(ctx, code).get(row["claim_id"])
        if fix:
            ui.md(f'<div style="margin-top:8px"><b>Suggested fix:</b> {ui.esc(_plain(_first(_fix_only(fix))))} '
                  f'<span style="color:#6B7F8C">(AI suggestion, not reviewed)</span></div>')
    st.write("")
    with st.expander("Technical details for reviewers"):
        _technical(ctx, row, dt)


def _render_v2(ctx):
    st_ = ctx.store
    dt = ctx.dtable
    ui.header("Plan Audit", "Check any line of any plan: what it says, and what the data shows now.")
    a = st_.audit_rows(ctx.run_id)
    if a is None or a.empty:
        ui.unavailable("claims", "No claims are loaded for Karnataka.", "<code>python db/load.py --claims data/processed</code>")
        return
    a = a.copy()
    a["verdict_key"] = a["label"].fillna("none")
    a["Claim"] = a.apply(lambda r: _plain(r["statement"]) + (f"  [{r['crop_variant']}]" if r["crop_variant"] else ""), axis=1)
    names = dict(zip(dt["census_code_2011"], dt["district_name"]))
    a["District"] = a["census_code_2011"].map(names).fillna(a["claim_district"])

    # ---- 3 controls
    opts = {0: "All districts", **district_options(dt)}
    if "audit_code" not in st.session_state and st.session_state.get("sel_code") in opts:
        st.session_state["audit_code"] = st.session_state["sel_code"]   # open on the district picked on the other pages
    c1, c2, c3 = st.columns([1.3, 2.2, 1.5])
    code = ui.district_select(opts, key="au_pick", label="District", state_key="audit_code", container=c1)
    result = c2.radio("Show", list(RESULT_OPTS), format_func=RESULT_OPTS.get, horizontal=True, key="au_result")
    text = c3.text_input("Search", placeholder="groundnut, rainfall, sowing…", key="au_text")
    with st.expander("More filters"):
        m1, m2, m3 = st.columns(3)
        types = sorted(a["claim_type"].dropna().unique())
        ctype = m1.multiselect("Kind of line", types, format_func=lambda t: TYPE_NAMES.get(t, t), placeholder="All kinds", key="au_type")
        crops = sorted({c for c in pd.concat([a["crop_variant"], a["crop"]]).dropna().unique() if c})
        crop = m2.selectbox("Crop", ["All crops"] + crops, key="au_crop")
        with m3:
            show_unchecked = st.checkbox("Also show lines that were not checked (general advice)", key="au_unchecked")
            disputed = st.checkbox("Only lines where the AI and the rule disagreed", key="au_disputed")

    m = pd.Series(True, index=a.index)
    if code:
        m &= a["census_code_2011"] == code
    if result != "all":
        m &= a["verdict_key"] == result
    elif not show_unchecked:
        m &= a["verdict_key"] != "none"
    if ctype:
        m &= a["claim_type"].isin(ctype)
    if crop != "All crops":
        m &= (a["crop_variant"] == crop) | (a["crop"] == crop)
    if text.strip():
        t = text.strip().lower()
        m &= a["statement"].str.lower().str.contains(t, regex=False, na=False)
    if disputed:
        m &= a["verifier"] == "disputed"
    flt = a[m].copy()
    # good examples first: rainfall amounts, onset, crops, sowing; rainy-day counts and advice last
    order = {"rainfall_normal": 0, "crop_area": 1, "sowing_window": 2, "monsoon_onset": 3}
    flt["_o"] = flt["claim_type"].map(order).fillna(5) + flt["statement"].str.contains("rainy days", case=False, na=False) * 4
    flt = flt.sort_values(["census_code_2011", "_o", "page"], kind="stable")
    sig = _sig(code, result, ctype, crop, text, disputed, show_unchecked, ctx.run_id)

    where = f"in {names.get(code, 'this district')}'s plan" if code else "across all plans"
    what = {"contradicted": "out-of-date", "supported": "still-true", "not_enough_evidence": "can't-tell", "all": ""}[result]
    ui.md(f'<div class="ma-section-sub" style="margin-top:6px">Showing <b>{len(flt):,}</b> {what} lines {where}.</div>'.replace("  ", " "))
    if flt.empty:
        ui.note("Nothing matches. Try another result or clear the search.", "warn")
        return

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        cols = {"": flt["label"].map(lambda l: PLAIN.get(l, ("–", "", ""))[0] if isinstance(l, str) else "–")}
        if not code:
            cols["District"] = flt["District"]
        cols["Line from the plan"] = flt["Claim"]
        cols["Page"] = flt["page"]
        tab = pd.DataFrame(cols)
        pos = ui.select_rows(tab.reset_index(drop=True), key=f"au_tbl_{sig}",
                             column_config={"Line from the plan": st.column_config.TextColumn(width="large")})
        st.caption("Click a line to see it on the right.")
    pos = 0 if pos is None or pos >= len(flt) else pos
    row = flt.iloc[pos]
    with right:
        _detail(ctx, row, dt)


# ====================================================================================================================
# Plan Audit as cards (Dec 2026, same look as District Explorer): the lines of a plan grouped by kind, each one in plain words.
# ====================================================================================================================
from screens.district import GLOSSARY  # noqa: E402

KIND_ORDER = ["rainfall_normal", "monsoon_onset", "sowing_window", "crop_area", "crop_production", "contingency_crop_change"]
PER_GROUP = 4


def _numbers_line(ctx, row, cited) -> str:
    """The evidence table squeezed into short 'X: then -> now (change)' lines."""
    df = _numbers(ctx, row, cited)
    if df is None:
        return ""
    out = []
    for r in df.to_dict("records"):
        then, now, ch, sure = r.get("Then", ""), r.get("Now", ""), r.get("Change", ""), r.get("Real or chance?", "")
        if then and now:
            core = f"{ui.esc(then)} → <b>{ui.esc(now)}</b>"
        else:
            core = f"<b>{ui.esc(then or now)}</b>"
        extra = ", ".join(x for x in (ch, sure) if x)
        out.append(f'{ui.esc(r.get("What", ""))}: {core}' + (f' <span style="color:#6B7F8C">({ui.esc(extra)})</span>' if extra else ""))
    return "<br>".join(out)


def _line_card(ctx, row, fixes, url) -> str:
    label = row["label"] if isinstance(row["label"], str) else None
    icon, word, color = PLAIN.get(label, ("–", "Not checked", ui.SLATE))
    tint = {"contradicted": ui.RED_BG, "supported": ui.GREEN_BG, "not_enough_evidence": ui.AMBER_BG}.get(label, "#EEF1F3")
    pg = i(row["page"]) if pd.notna(row["page"]) else None
    link = (f' · <a href="{ui.esc(url)}#page={pg}" target="_blank">open page {pg} ↗</a>' if url and pg else (f" · page {pg}" if pg else ""))
    crop = f" [{ui.esc(row['crop_variant'])}]" if row["crop_variant"] else ""
    body = [f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">'
            f'<span class="ma-pill" style="color:{color};background:{tint}"><i>{icon}</i>{word}</span>'
            f'<span style="font-size:12px;color:#6B7F8C">{link.lstrip(" ·")}</span></div>',
            f'<div style="margin-bottom:6px"><b>Plan:</b> “{ui.esc(_plain(row["statement"]))}”{crop}</div>']
    if pd.notna(row["verdict_id"]):
        d = ctx.store.verdict_detail(int(row["verdict_id"]))
        detail = d.iloc[0].to_dict() if d is not None and not d.empty else {}
        cj = ui.parse_json(detail.get("cited_call_ids"))
        cited = set(cj) if isinstance(cj, list) else set()
        expl = re.sub(r"\s*\[c\d+\](\[c\d+\])*", "", str(detail.get("explanation") or ""))
        if expl:
            body.append(f'<div style="margin-bottom:6px"><b>Data now:</b> {ui.esc(_plain(_first(expl)))}</div>')
        nums = _numbers_line(ctx, row, cited)
        if nums:
            body.append(f'<div style="margin-bottom:6px;padding:6px 10px;background:#F4F7F8;border-radius:8px;font-size:13.5px">{nums}</div>')
        if label == "contradicted":
            why = WHY_PLAIN.get(row["reason"]) if isinstance(row["reason"], str) else None
            if why:
                body.append(f'<div style="margin-bottom:6px"><b>Why:</b> {why}</div>')
            fix = fixes.get(row["claim_id"])
            if fix:
                body.append(f'<div><b>Fix:</b> {ui.esc(_plain(_first(_fix_only(fix))))} <span style="color:#6B7F8C">(AI suggestion)</span></div>')
    else:
        body.append('<div style="color:#6B7F8C">Not checked: general advice, which data cannot prove right or wrong.</div>')
    return f'<div class="ma-card" style="margin-bottom:10px;border-left:4px solid {color}">' + "".join(body) + "</div>"


def render(ctx):
    st_ = ctx.store
    dt = ctx.dtable
    ui.header("Plan Audit", "Every checkable line of a district plan, and what 2011-2025 data says about it.")
    a = st_.audit_rows(ctx.run_id)
    if a is None or a.empty:
        ui.unavailable("claims", "No claims are loaded for Karnataka.", "<code>python db/load.py --claims data/processed</code>")
        return
    a = a.copy()
    a["verdict_key"] = a["label"].fillna("none")

    opts = district_options(dt)
    if st.session_state.get("audit_code") not in opts and st.session_state.get("sel_code") in opts:
        st.session_state["audit_code"] = st.session_state["sel_code"]
    c1, c2 = st.columns([1.2, 2])
    code = ui.district_select(opts, key="au_pick", label="District", state_key="audit_code", container=c1)
    text = c2.text_input("Search the plan", placeholder="for example groundnut, rainfall, sowing", key="au_text")
    with st.expander("What do Still holds, Out of date and Can't tell mean?"):
        ui.md(GLOSSARY)

    d = a[a["census_code_2011"] == code]
    checked = d[d["verdict_key"] != "none"]
    n = {k: int((checked["verdict_key"] == k).sum()) for k in ("contradicted", "supported", "not_enough_evidence")}
    ui.cards([
        {"label": "✕ Out of date", "value": ui.fmt_int(n["contradicted"]), "sub": "lines the data now disagrees with", "tone": "red"},
        {"label": "✓ Still holds", "value": ui.fmt_int(n["supported"]), "sub": "lines the data still agrees with", "tone": "green"},
        {"label": "? Can't tell", "value": ui.fmt_int(n["not_enough_evidence"]), "sub": "lines the data cannot settle", "tone": "amber"},
    ])
    labels = {"contradicted": "✕ Out of date", "supported": "✓ Still holds", "not_enough_evidence": "? Can't tell"}
    show = st.radio("Show the lines that are", list(labels), format_func=labels.get, horizontal=True, key="au_show")

    view = checked[checked["verdict_key"] == show]
    if text.strip():
        view = view[view["statement"].str.lower().str.contains(text.strip().lower(), regex=False, na=False)]
    if view.empty:
        ui.note("No lines match. Pick another result above or clear the search.")
        return

    url = plan_url(st_, code)
    fixes = _fixes(ctx, code) if show == "contradicted" else {}
    kinds = [k for k in KIND_ORDER if k in set(view["claim_type"])] + sorted(set(view["claim_type"]) - set(KIND_ORDER))
    for kind in kinds:
        g = view[view["claim_type"] == kind].copy()
        g["_days"] = g["statement"].str.contains("rainy days", case=False, na=False)
        g = g.sort_values(["_days", "page"])
        rule = g["rule_type"].dropna()
        how = HOW_PLAIN.get(str(rule.iloc[0])) if len(rule) else None
        ui.section(f"{TYPE_NAMES.get(kind, kind)} · {len(g)} line{'s' if len(g) != 1 else ''}",
                   f"How we checked: {how}" if how else "")
        for _, r in g.head(PER_GROUP).iterrows():
            ui.md(_line_card(ctx, r, fixes, url))
        if len(g) > PER_GROUP:
            with st.expander(f"Show {len(g) - PER_GROUP} more {TYPE_NAMES.get(kind, kind).lower()} lines"):
                for _, r in g.iloc[PER_GROUP:].iterrows():
                    ui.md(_line_card(ctx, r, fixes, url))

    st.write("")
    # a toggle, not an expander: the technical view has expanders of its own, and Streamlit does not allow nesting them
    if st.toggle("Show technical details for reviewers (how the system decided one line)", key="au_tech_on"):
        pick_rows = view.reset_index(drop=True)
        k = st.selectbox("Line", range(len(pick_rows)), format_func=lambda j: _plain(pick_rows.loc[j, "statement"])[:110], key=f"au_tech_{code}_{show}")
        _technical(ctx, pick_rows.loc[k], dt)
