"""Model Evaluation: how well the four systems do on the 300-claim test set, what the Verifier changes, and how the runs were set up.

Everything is computed from stored predictions and answer keys. A part whose runs are not loaded says so instead of showing numbers.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import calc
import ui

SYSTEM_NAMES = {"E1_rules": "E1 Rules only", "E2_single_llm": "E2 Single LLM", "E3_agents_no_verifier": "E3 Agents, no Verifier", "E4_full": "E4 Full system"}
SYSTEM_ORDER = list(SYSTEM_NAMES)
KEY_INFO = {
    "real200": "200 real claims, labelled by people. This is the key that says how well a system does on real plan claims.",
    "planted_100": "100 claims where an error was planted on purpose, so the right answer is known by construction.",
    "key_300": "All 300 claims of the evaluation set.",
}
LABEL_ORDER = list(calc.LABELS)
LABEL_NAME = {k: v[1] for k, v in ui.VERDICTS.items()}


def nice(system: str) -> str:
    return SYSTEM_NAMES.get(system, system)


@st.cache_data(show_spinner=False)
def _scores(gold: tuple, pred: tuple) -> dict:
    return calc.system_scores(list(gold), list(pred))


def latest_per_system(p: pd.DataFrame) -> pd.DataFrame:
    return p[p["run_id"] == p.groupby("system")["run_id"].transform("max")]


def _ordered(systems):
    return sorted(systems, key=lambda s: (SYSTEM_ORDER.index(s) if s in SYSTEM_ORDER else 99, s))


def status_strip(rm: pd.DataFrame, preds: pd.DataFrame, labels_loaded: bool = False):
    names = set(rm["name"]) if not rm.empty else set()
    planted_loaded = bool(((rm["kind"] == "karnataka") & rm["planted"] & (rm["verdicts"] > 0)).any()) if not rm.empty else False
    items = [("Karnataka run (ka_normal)", "ka_normal" in names), ("Planted-error run on Karnataka", planted_loaded),
             ("No-Verifier run (ka_noverifier)", "ka_noverifier" in names), ("300-claim evaluation, four systems", not preds.empty),
             ("Karnataka hand labels", labels_loaded)]
    html = "".join(f'<span class="ma-pill" style="margin:0 8px 6px 0;color:{ui.GREEN if ok else ui.SLATE};background:{ui.GREEN_BG if ok else ui.SLATE_BG}">'
                   f'<i>{"✓" if ok else "–"}</i>{ui.esc(t)}: {"loaded" if ok else "not loaded"}</span>' for t, ok in items)
    ui.md(f'<div style="margin:2px 0 6px">{html}</div>')


def dot_chart(df: pd.DataFrame, metric: str, title: str):
    d = df.assign(system_name=df["system"].map(nice))
    order = [nice(s) for s in _ordered(df["system"])]
    base = alt.Chart(d).encode(y=alt.Y("system_name:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    rule = base.mark_rule(strokeWidth=3, color=ui.TEAL, opacity=0.55).encode(x=alt.X(f"{metric}_lo:Q", title=title, scale=alt.Scale(domain=[0, 1])), x2=f"{metric}_hi:Q")
    pt = base.mark_point(filled=True, size=130, color=ui.NAVY, opacity=1).encode(
        x=alt.X(f"{metric}:Q"), tooltip=[alt.Tooltip("system_name:N", title="System"), alt.Tooltip(f"{metric}:Q", title=title, format=".3f"),
                                         alt.Tooltip(f"{metric}_lo:Q", title="95% CI low", format=".3f"), alt.Tooltip(f"{metric}_hi:Q", title="95% CI high", format=".3f")])
    return (rule + pt).properties(height=ui.plot_h(46 * len(d)))


def _ci(v, lo, hi, nd=3):
    return f"{v:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})"


def tab_eval(ctx, preds: pd.DataFrame, rm: pd.DataFrame):
    st_ = ctx.store
    ui.note("This is a separate test set of 300 claims (200 real, 100 with a planted error). It is not the Karnataka run, and its numbers do not describe the Karnataka verdicts directly.")
    if preds.empty:
        ui.unavailable("four-system comparison", "No evaluation predictions are in the database, so no accuracy or macro-F1 can be shown.",
                       "<code>python db/load.py --eval runs/30sep --keys data/p3_keys</code>")
        return
    preds = latest_per_system(preds)
    keys = sorted(preds["key_name"].unique())
    key = st.selectbox("Answer key", keys, index=keys.index("real200") if "real200" in keys else 0, key="ev_key")
    ui.md(f'<div class="ma-section-sub">{ui.esc(KEY_INFO.get(key, "A subset of the evaluation set with its own answer labels."))}</div>')
    k = preds[preds["key_name"] == key]

    rows, plot = [], []
    for system in _ordered(k["system"].unique()):
        s = k[k["system"] == system].sort_values("eval_id")
        sc = _scores(tuple(s["gold"]), tuple(s["pred"]))
        rows.append({"System": nice(system), "Items": sc["n"], "Accuracy (95% CI)": _ci(sc["accuracy"], sc["accuracy_lo"], sc["accuracy_hi"]),
                     "Macro-F1 (95% CI)": _ci(sc["macro_f1"], sc["macro_f1_lo"], sc["macro_f1_hi"]),
                     "Abstained": sc["abstained"], "Accuracy when answering (%)": None if sc["selective_accuracy_pct"] is None else round(sc["selective_accuracy_pct"], 1),
                     "Wrong and confident": f'{sc["wrong_confident"]} of {sc["answered"]}'})
        plot.append({"system": system, **{x: sc[x] for x in ("accuracy", "accuracy_lo", "accuracy_hi", "macro_f1", "macro_f1_lo", "macro_f1_hi")}})
    plot = pd.DataFrame(plot)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        ui.show_chart(dot_chart(plot, "macro_f1", "Macro-F1 with 95% interval"))
    with c2:
        ui.show_chart(dot_chart(plot, "accuracy", "Accuracy with 95% interval"))
    ui.show_df(pd.DataFrame(rows))
    ui.md('<div class="ma-section-sub">Accuracy counts not enough evidence as an answer. Macro-F1 is the mean F1 over the labels present in the key, so a system cannot score well by '
          'always giving the common label. Intervals are 95% percentile bootstraps over claims (2,000 resamples, seed 0), as in <code>p4_eval</code>. '
          '<b>Wrong and confident</b> = answered supported or contradicted and was wrong. Small keys give wide intervals; read differences between systems with that in mind.</div>')
    if key == "planted_100":
        ui.note("On the planted key a high score shows that errors made on purpose can be found. It is not the accuracy on real plan claims; use the real200 key for that.", "warn")

    with st.expander("Where the answers differ: confusion table for one system"):
        sys_pick = st.selectbox("System", _ordered(k["system"].unique()), format_func=nice, key="ev_conf")
        s = k[k["system"] == sys_pick]
        ct = pd.crosstab(pd.Categorical(s["gold"], LABEL_ORDER), pd.Categorical(s["pred"], LABEL_ORDER), dropna=False)
        ct.index = [LABEL_NAME[x] for x in LABEL_ORDER]
        ct.columns = [LABEL_NAME[x] for x in LABEL_ORDER]
        ct.index.name = "Answer key says"
        st.dataframe(ct, **ui.STRETCH)
        st.caption("Rows: the answer key. Columns: what the system said.")

    # ------------------------------------------------------------------ planted errors, 300-claim set
    ui.section("Planted errors caught", "Claims with a deliberately planted error. A system catches one when it answers contradicted.")
    pc = st_.planted_catch()
    pc = pc[pc["source"] == "p3_key"] if pc is not None and not pc.empty else pd.DataFrame()
    if pc.empty:
        ui.unavailable("planted-error detection", "No evaluation predictions on planted claims are loaded.", "<code>python db/load.py --eval runs/30sep --keys data/p3_keys</code>")
    else:
        ev_runs = rm[rm["kind"] == "eval"].sort_values("run_id")
        latest = ev_runs.groupby("system").tail(1)
        sysmap = dict(zip(latest["name"], latest["system"]))
        pc = pc[pc["run_name"].isin(sysmap)].assign(system=lambda x: x["run_name"].map(sysmap))
        pc["caught_pct"] = (100 * pc["caught_as_run"] / pc["n"]).round(1)
        total = pc.groupby("system")[["n", "caught_as_run"]].sum().reset_index()
        total["error_type"] = "All planted claims"
        total["caught_pct"] = (100 * total["caught_as_run"] / total["n"]).round(1)
        both = pd.concat([pc[["system", "error_type", "n", "caught_as_run", "caught_pct"]], total[["system", "error_type", "n", "caught_as_run", "caught_pct"]]])
        both["System"] = both["system"].map(nice)
        order = [nice(x) for x in _ordered(both["system"].unique())]
        chart = alt.Chart(both).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("error_type:N", title=None, sort=None), x=alt.X("caught_pct:Q", title="Caught (%)", scale=alt.Scale(domain=[0, 100])),
            yOffset=alt.YOffset("System:N", sort=order),
            color=alt.Color("System:N", title=None, sort=order, scale=alt.Scale(domain=order, range=[ui.SLATE, "#A9B8C2", ui.AMBER, ui.TEAL][:len(order)])),
            tooltip=["System:N", "error_type:N", alt.Tooltip("caught_as_run:Q", title="Caught"), alt.Tooltip("n:Q", title="Planted"), alt.Tooltip("caught_pct:Q", title="Caught (%)")]
        ).properties(height=ui.plot_h(max(160, 84 * both["error_type"].nunique())))
        try:
            ui.show_chart(chart)
        except Exception:  # an older Altair without yOffset: the table below still shows everything
            st.caption("Chart needs a newer Altair; the table below has the same numbers.")
        wide = both.assign(cell=both["caught_as_run"].astype(int).astype(str) + " of " + both["n"].astype(int).astype(str) + " (" + both["caught_pct"].astype(str) + "%)")
        wide = wide.pivot_table(index="error_type", columns="System", values="cell", aggfunc="first").reset_index().rename(columns={"error_type": "Error type"})
        ui.show_df(wide[["Error type"] + [c for c in order if c in wide.columns]])
        st.caption("Planted-error detection is not accuracy on real claims: the planted errors are made to be wrong in a particular, detectable way.")

    # ------------------------------------------------------------------ verifier ablation on the 300-claim set
    ui.section("Verifier ablation", "Same agents with and without the Verifier (E3 against E4), on the selected answer key.")
    e3 = k[k["system"] == "E3_agents_no_verifier"].set_index("eval_id")
    e4 = k[k["system"] == "E4_full"].set_index("eval_id")
    if e3.empty or e4.empty:
        ui.unavailable("Verifier ablation", "Needs both E3 (agents without Verifier) and E4 (full system) predictions on this key.")
    else:
        j = e3[["gold", "pred"]].join(e4[["pred"]], lsuffix="_e3", rsuffix="_e4", how="inner")
        changed = j[j["pred_e3"] != j["pred_e4"]]
        fixed = int(((j["pred_e3"] != j["gold"]) & (j["pred_e4"] == j["gold"])).sum())
        broken = int(((j["pred_e3"] == j["gold"]) & (j["pred_e4"] != j["gold"])).sum())
        ui.cards([{"label": "Items compared", "value": ui.fmt_int(len(j))}, {"label": "Labels changed by the Verifier", "value": ui.fmt_int(len(changed)),
                  "sub": ui.fmt_pct(calc.share(len(changed), len(j)), 1) + " of items", "tone": "teal"},
                  {"label": "Changed to the right answer", "value": ui.fmt_int(fixed), "tone": "green"},
                  {"label": "Changed to a wrong answer", "value": ui.fmt_int(broken), "tone": "red"}])
        if len(changed):
            x = pd.crosstab(pd.Categorical(changed["pred_e3"], LABEL_ORDER).rename_categories(LABEL_NAME), pd.Categorical(changed["pred_e4"], LABEL_ORDER).rename_categories(LABEL_NAME), dropna=False)
            x.index.name = "E3 said"
            x.columns.name = "E4 said"
            st.dataframe(x, **ui.STRETCH)
        else:
            st.caption("The Verifier changed no label on this key.")


def tab_karnataka(ctx, rm: pd.DataFrame):
    st_ = ctx.store
    ui.section("Planted errors on the Karnataka plans", "The same plans with errors planted in their text, run through the full system.")
    pc = st_.planted_catch()
    pc = pc[pc["source"] == "diff"] if pc is not None and not pc.empty else pd.DataFrame()
    if pc.empty:
        ui.unavailable("planted errors on Karnataka", "No planted-version Karnataka run is loaded, so there is nothing to count.",
                       "<code>python db/load.py --run ka_planted runs/ka_planted</code> after that run has finished")
    else:
        pc = pc.assign(caught_pct=(100 * pc["caught_as_run"] / pc["n"]).round(1), caught_code_final_pct=(100 * pc["caught_code_final"] / pc["n"]).round(1))
        tab = pc.rename(columns={"run_name": "Run", "error_type": "Error type", "n": "Planted", "caught_as_run": "Caught", "caught_pct": "Caught (%)",
                                 "caught_code_final": "Caught if code rule decided", "caught_code_final_pct": "Caught if code rule decided (%)", "no_verdict": "No verdict"})
        ui.show_df(tab[["Run", "Error type", "Planted", "Caught", "Caught (%)", "Caught if code rule decided", "Caught if code rule decided (%)", "No verdict"]])
        st.caption("Caught = the planted claim got a contradicted verdict. 'No verdict' means the claim never reached the agents.")

    ui.section("Verifier effect on Karnataka", "ka_normal (with the Verifier) against ka_noverifier, claim by claim.")
    ve = st_.verifier_effect()
    if ve is None or ve.empty:
        ui.unavailable("Verifier effect", "Both ka_normal and ka_noverifier are needed, and the second is not loaded.",
                       "<code>python db/load.py --run ka_noverifier runs/ka_noverifier</code> after that run has finished")
    else:
        n, diff = len(ve), int(ve["differs"].sum())
        ui.cards([{"label": "Verdicts compared", "value": ui.fmt_int(n)}, {"label": "Label changed by the Verifier", "value": ui.fmt_int(diff),
                  "sub": ui.fmt_pct(calc.share(diff, n), 1) + " of verdicts", "tone": "teal"}])
        both = ve.dropna(subset=["label_with_verifier", "label_no_verifier"])
        if len(both) < n:
            k = n - len(both)
            ui.note(f"{k} {'verdict is' if k == 1 else 'verdicts are'} in only one of the two runs (for example a district not yet loaded in both) and left out of the table.", "warn")
        x = pd.crosstab(both["label_no_verifier"].map(ui.verdict_text), both["label_with_verifier"].map(ui.verdict_text))
        x.columns = [f"With Verifier: {c}" for c in x.columns]
        x.index.name = "Without Verifier"
        ui.show_df(x.reset_index())
        if diff:
            ch = st_.verifier_changes()
            if ch is not None and not ch.empty:
                tab = pd.DataFrame({"With Verifier": ch["label_with_verifier"].map(lambda v: ui.verdict_text(v) if isinstance(v, str) else "no verdict"),
                                    "Without Verifier": ch["label_no_verifier"].map(lambda v: ui.verdict_text(v) if isinstance(v, str) else "no verdict"),
                                    "Claim type": ch["claim_type"], "Claim": ch["statement"], "Page": ch["page"]})
                ui.show_df(tab)
        st.caption("A change shows what the Verifier does, not whether it was right. Accuracy against hand labels is on the 'Karnataka accuracy' tab.")


KA_SYSTEM_NOTE = {"Full system (code check final)": "the full system, with the code rule's answer used where the Judge and the rule disagreed",
                  "Full system (as the run wrote it)": "the full system exactly as the run wrote it",
                  "Code rules only": "the code rules alone, no language model",
                  "Agents without Verifier": "the agents without the Verifier"}


def _ka_chart(sc: pd.DataFrame):
    d = sc.assign(system_name=sc["system"])
    order = list(d["system_name"])
    base = alt.Chart(d).encode(y=alt.Y("system_name:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    rule = base.mark_rule(strokeWidth=3, color=ui.TEAL, opacity=0.55).encode(x=alt.X("accuracy_lo:Q", title="Accuracy on hand-labelled Karnataka claims", scale=alt.Scale(domain=[0, 1])), x2="accuracy_hi:Q")
    pt = base.mark_point(filled=True, size=130, color=ui.NAVY, opacity=1).encode(
        x="accuracy:Q", tooltip=[alt.Tooltip("system_name:N", title="System"), alt.Tooltip("accuracy:Q", title="Accuracy", format=".3f"),
                                 alt.Tooltip("accuracy_lo:Q", title="95% CI low", format=".3f"), alt.Tooltip("accuracy_hi:Q", title="95% CI high", format=".3f")])
    return (rule + pt).properties(height=ui.plot_h(46 * len(d)))


def tab_ka_accuracy(ctx):
    st_ = ctx.store
    ui.section("Accuracy on Karnataka claims", "How often each system agrees with a person who read the plan, on a sample of real Karnataka claims.")
    sc = st_.karnataka_label_scores()
    if sc is None or sc.empty:
        ui.unavailable("Karnataka accuracy", "No hand labels are loaded yet, so the dashboard cannot say how often the systems are right on Karnataka claims. "
                       "The runs and the planted-error counts do not measure that.",
                       "<code>python db/load.py --karnataka-labels &lt;scored folder&gt;</code> once the labels have been collected and scored "
                       "(<code>scoring/p5_karnataka_labels.py</code>)")
        return
    items = st_.karnataka_label_items()
    n = int(sc["n_claims"].max())
    counts = items["label"].value_counts() if items is not None and not items.empty else pd.Series(dtype=int)
    single = bool(items is not None and not items.empty and (items["basis"] == "single").all())
    ui.cards([{"label": "Claims labelled by a person", "value": ui.fmt_int(n), "sub": "sampled by claim type, not by any verdict", "tone": "teal"},
              {"label": "Supported", "value": ui.fmt_int(counts.get("supported", 0))},
              {"label": "Contradicted", "value": ui.fmt_int(counts.get("contradicted", 0))},
              {"label": "Not enough evidence", "value": ui.fmt_int(counts.get("not_enough_evidence", 0))}])
    if single:
        ui.note("Each claim was labelled by one person, so there is no agreement figure and no second opinion. "
                f"With {n} claims the 95% interval is about plus or minus 13 points at 50% accuracy, so small differences between systems mean little.", "warn")
    chart = sc.assign(accuracy=sc["accuracy"].astype(float), accuracy_lo=sc["accuracy_lo"].astype(float), accuracy_hi=sc["accuracy_hi"].astype(float))
    st.altair_chart(_ka_chart(chart), use_container_width=True)
    tab = pd.DataFrame({"System": sc["system"],
                        "Accuracy (95% CI)": [_ci(a, lo, hi, 2) if pd.notna(a) else "n/a" for a, lo, hi in zip(sc["accuracy"], sc["accuracy_lo"], sc["accuracy_hi"])],
                        "Answered": sc["answered"], "Coverage": sc["coverage"].map(lambda x: ui.fmt_pct(100 * x, 0)),
                        "Accuracy when answered (95% CI)": [_ci(a, lo, hi, 2) if pd.notna(a) else "n/a"
                                                           for a, lo, hi in zip(sc["answered_only_accuracy"], sc["answered_only_lo"], sc["answered_only_hi"])],
                        "Wrong and confident": sc["wrong_confident"], "Abstained, person had an answer": sc["abstained_but_gold_had_answer"],
                        "Macro-F1": sc["macro_f1"].round(3)})
    ui.show_df(tab)
    st.caption("Accuracy counts 'not enough evidence' as an answer when the person also said so. 'Wrong and confident' = the system said supported or "
               "contradicted and the person said something else. Each claim is one row; a claim naming several crops is rolled up (contradicted if any crop is).")
    bt = st_.karnataka_label_by_type()
    if bt is not None and not bt.empty:
        with st.expander("By claim type (small groups: descriptive only)"):
            keep = bt[bt["system"] == sc["system"].iloc[0]]
            wide = bt.pivot_table(index="rule_type", columns="system", values="accuracy", aggfunc="first")
            wide.insert(0, "Claims", keep.set_index("rule_type")["n"])
            ui.show_df(wide.reset_index().rename(columns={"rule_type": "Claim type"}))


P3_VERSION_NAME = {"A": "A: AI alone", "B": "B: AI + grounding check", "C": "C: AI + grounding + rules (full system)", "D": "D: code rules only (no AI)"}
P3_COLORS = ["#D55E00", "#0072B2", "#009E73", "#444444"]


def _num(df: pd.DataFrame, cols) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def _p3_chart(cv: pd.DataFrame):
    d = _num(cv, ["tau", "coverage", "answered_only_accuracy", "answered_only_lo", "answered_only_hi", "answered", "wrong_confident"])
    d = d[d["answered_only_accuracy"].notna()].copy()
    d["Version"] = d["version"].map(P3_VERSION_NAME)
    d["cut"] = d["tau"].map(lambda t: "no cut (all answers)" if t == 0 else f"{t:.2f} of the tries agree" if pd.notna(t) else "one answer, no tries")
    order = list(P3_VERSION_NAME.values())
    color = alt.Color("Version:N", sort=order, scale=alt.Scale(domain=order, range=P3_COLORS), legend=alt.Legend(title=None))
    tip = [alt.Tooltip("Version:N"), alt.Tooltip("cut:N", title="Confidence cut"), alt.Tooltip("answered:Q", title="Claims answered"),
           alt.Tooltip("coverage:Q", title="Coverage", format=".2f"), alt.Tooltip("answered_only_accuracy:Q", title="Accuracy when answered", format=".2f"),
           alt.Tooltip("wrong_confident:Q", title="Wrong and confident")]
    base = alt.Chart(d[d["version"] != "D"]).encode(x=alt.X("coverage:Q", title="Coverage: share of the claims the tool answers", scale=alt.Scale(domain=[0, 1])),
                                                    y=alt.Y("answered_only_accuracy:Q", title="Accuracy when it answers", scale=alt.Scale(domain=[0, 1])), color=color)
    line = base.mark_line(strokeWidth=2.5)
    pts = base.mark_point(filled=True, size=90, opacity=1).encode(tooltip=tip)
    dpt = alt.Chart(d[d["version"] == "D"]).mark_point(filled=True, size=170, shape="square", opacity=1).encode(
        x="coverage:Q", y="answered_only_accuracy:Q", color=color, tooltip=tip)
    return (line + pts + dpt).properties(height=ui.plot_h(300))


def tab_phase3(ctx):
    st_ = ctx.store
    ui.section("Phase 3: does the AI know when it is guessing?",
               "The same claims run as three AI versions plus the code rules. Each AI version answers once at temperature 0 and then three more times "
               "with some randomness; the share of tries that agree is its confidence.")
    sc = st_.phase3_scores()
    if sc is None or sc.empty:
        ui.unavailable("Phase 3 results", "The Phase 3 runs (versions A, B and C, three repeat tries each) have not been scored and loaded yet.",
                       "<code>python p4_eval/run_phase3.py</code>, then <code>python scoring/p5_phase3.py</code>, then "
                       "<code>python db/load.py --phase3 &lt;results folder&gt;</code>")
        return
    sc = _num(sc, ["n_claims", "accuracy", "accuracy_lo", "accuracy_hi", "answered", "coverage", "answered_correct", "answered_only_accuracy",
                   "answered_only_lo", "answered_only_hi", "wrong_confident"])
    main = sc[sc["system"].str.contains(r"^[ABC] t0|^D:", regex=True)]
    n = int(sc["n_claims"].max())
    wc = {r.system[0]: int(r.wrong_confident) for r in main.itertuples()}
    st_stab = st_.phase3_stability()
    ui.cards([{"label": "Claims labelled by P1", "value": ui.fmt_int(n), "sub": "one labeller, so intervals are wide", "tone": "teal"}]
             + [{"label": f"Wrong and confident, {k}", "value": ui.fmt_int(wc[k]), "sub": P3_VERSION_NAME[k].split(": ")[1]} for k in "ABCD" if k in wc])
    ui.note(f"All claims were labelled by one person, so there is no agreement figure. With {n} claims the 95% interval is about plus or minus 13 points at 50% "
            "accuracy: read differences between versions as indications, not proof.", "warn")

    def table(df):
        return pd.DataFrame({"System": df["system"], "Accuracy (95% CI)": [_ci(a, lo, hi, 2) if pd.notna(a) else "n/a" for a, lo, hi in zip(df["accuracy"], df["accuracy_lo"], df["accuracy_hi"])],
                             "Answered": df["answered"].astype(int), "Coverage": df["coverage"].map(lambda x: ui.fmt_pct(100 * x, 0)),
                             "Accuracy when answered (95% CI)": [_ci(a, lo, hi, 2) if pd.notna(a) and m else "n/a" for a, lo, hi, m in
                                                                zip(df["answered_only_accuracy"], df["answered_only_lo"], df["answered_only_hi"], df["answered"])],
                             "Wrong and confident": df["wrong_confident"].astype(int)})

    ui.md("<b>One answer per version (temperature 0)</b>")
    ui.show_df(table(main))
    cv = st_.phase3_curve()
    if cv is not None and not cv.empty:
        ui.md("<b>Answer only when sure</b>: accuracy against coverage. Moving right along a line answers more claims; a version that knows when it is guessing rises as you move left.")
        ui.show_chart(_p3_chart(cv))
        c = _num(cv, ["tau", "coverage", "answered_only_accuracy", "answered_only_lo", "answered_only_hi"]).copy()
        c["Version"] = c["version"].map(P3_VERSION_NAME)
        c["Confidence cut"] = c["tau"].map(lambda t: "no cut" if t == 0 else f"{t:.2f}" if pd.notna(t) else "none (one answer)")
        ui.show_df(pd.DataFrame({"Version": c["Version"], "Cut: share of tries that agree": c["Confidence cut"], "Answered": c["answered"].astype(int),
                                 "Coverage": c["coverage"].map(lambda x: ui.fmt_pct(100 * x, 0)),
                                 "Accuracy when answered (95% CI)": [_ci(a, lo, hi, 2) if pd.notna(a) else "n/a" for a, lo, hi in
                                                                    zip(c["answered_only_accuracy"], c["answered_only_lo"], c["answered_only_hi"])],
                                 "Wrong and confident": c["wrong_confident"].astype(int)}))
    if st_stab is not None and not st_stab.empty:
        s2 = _num(st_stab, ["claims", "all_3_tries_identical", "t0_equals_all_tries"])
        ui.md("<b>Stability</b>: how often the three repeat tries gave the same label.")
        ui.show_df(pd.DataFrame({"Version": s2["version"].map(P3_VERSION_NAME), "Claims": s2["claims"].astype(int),
                                 "All 3 tries identical": [f"{int(a)} ({ui.fmt_pct(100 * a / m, 0)})" for a, m in zip(s2["all_3_tries_identical"], s2["claims"])],
                                 "Same as the temperature-0 answer in all 3": [f"{int(a)} ({ui.fmt_pct(100 * a / m, 0)})" for a, m in zip(s2["t0_equals_all_tries"], s2["claims"])]}))
    rest = sc[~sc.index.isin(main.index)]
    if not rest.empty:
        with st.expander("Each repeat try and the vote of the three tries"):
            ui.show_df(table(rest))
    pw = st_.phase3_pairwise()
    if pw is not None and not pw.empty:
        with st.expander("Paired tests between versions (exact McNemar, temperature-0 answers)"):
            ui.show_df(pd.DataFrame({"Version 1": pw["system_1"], "Version 2": pw["system_2"], "1 right, 2 wrong": pw["a_right_b_wrong"],
                                     "1 wrong, 2 right": pw["a_wrong_b_right"], "p": pd.to_numeric(pw["p"]).map(lambda x: f"{x:.3g}")}))
    st.caption("Confidence = share of the 3 repeat tries (temperature 0.7) that give the same label as the temperature-0 answer. A claim is 'answered' when the "
               "temperature-0 label is supported or contradicted and its confidence reaches the cut. 'Wrong and confident' = answered, and the person said something else. "
               "D (code rules only) gives the same answer every time, so it is one point.")


def tab_runs(ctx, rm: pd.DataFrame):
    if rm is None or rm.empty:
        ui.unavailable("run settings", "No runs are loaded.", "<code>python db/load.py --run ka_normal runs/ka_normal</code>")
        return
    t = rm.copy()
    for c in ("started_at", "loaded_at"):
        t[c] = pd.to_datetime(t[c], errors="coerce").dt.strftime("%d %b %Y %H:%M")
    t["rules_hash"] = t["rules_hash"].map(lambda h: h[:10] if isinstance(h, str) else h)
    tab = t[["name", "kind", "system", "planted", "verifier", "model", "verdicts", "disputed", "llm_calls", "input_tokens", "output_tokens", "verdict_hours",
             "started_at", "loaded_at", "rules_hash"]]
    tab.columns = ["Run", "Kind", "System", "Planted version", "Verifier", "Model", "Verdicts", "Disputed", "LLM calls", "Input tokens", "Output tokens",
                   "Verdict hours", "Started", "Loaded", "Rules hash"]
    ui.show_df(tab)
    st.caption("Verdicts are counted per claim and crop. Evaluation runs store predictions rather than verdicts, so their verdict count is 0.")
    pick = st.selectbox("Prompt versions and notes for a run", list(rm["name"]), key="ev_run")
    r = rm[rm["name"] == pick].iloc[0]
    pv = ui.parse_json(r["prompt_versions"])
    if pv:
        st.json(pv, expanded=False)
    else:
        st.caption("No prompt versions stored for this run.")
    if isinstance(r["notes"], str) and r["notes"].strip():
        ui.note(ui.esc(r["notes"]))


def render(ctx):
    st_ = ctx.store
    ui.header("Model Evaluation", "How the four systems compare on a 300-claim test set, what the Verifier changes, and how each run was set up.")
    rm = st_.run_meta()
    preds = st_.eval_predictions()
    preds = preds if preds is not None else pd.DataFrame()
    ka_scores = st_.karnataka_label_scores()
    status_strip(rm if rm is not None else pd.DataFrame(), preds, labels_loaded=ka_scores is not None and not ka_scores.empty)
    t1, t2, t4, t5, t3 = st.tabs(["300-claim evaluation", "Karnataka run checks", "Karnataka accuracy", "Phase 3: sure or guessing", "Runs and settings"])
    with t1:
        tab_eval(ctx, preds, rm if rm is not None else pd.DataFrame())
    with t2:
        tab_karnataka(ctx, rm if rm is not None else pd.DataFrame())
    with t4:
        tab_ka_accuracy(ctx)
    with t5:
        tab_phase3(ctx)
    with t3:
        tab_runs(ctx, rm)
