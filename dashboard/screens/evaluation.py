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


PLANTED_NAMES = {"crop_not_grown": "Crop not grown", "onset_shift_4w": "Onset moved 4 weeks", "rainfall_x1.6": "Rainfall ×1.6",
                 "sowing_shift_6w": "Sowing moved 6 weeks"}


def bar_chart(df: pd.DataFrame, metric: str, title: str, pct: bool):
    """One bar per system, the value written at the end of the bar (accuracy as %, macro-F1 as 0-1)."""
    d = df.assign(system_name=df["system"].map(nice), v=df[metric] * (100 if pct else 1))
    d["lab"] = d["v"].map(lambda x: f"{x:.0f}%" if pct else f"{x:.2f}")
    order = [nice(s) for s in _ordered(df["system"])]
    base = alt.Chart(d).encode(y=alt.Y("system_name:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
                               x=alt.X("v:Q", title=title, scale=alt.Scale(domain=[0, 100 if pct else 1])))
    bars = base.mark_bar(cornerRadiusEnd=3, color=ui.TEAL, size=26).encode(
        tooltip=[alt.Tooltip("system_name:N", title="System"), alt.Tooltip("lab:N", title=title)])
    text = base.mark_text(align="left", dx=6, fontSize=13, fontWeight="bold", color=ui.NAVY).encode(text="lab:N")
    return (bars + text).properties(height=ui.plot_h(46 * len(d)))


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
        ui.show_chart(bar_chart(plot, "macro_f1", "Macro-F1", pct=False))
    with c2:
        ui.show_chart(bar_chart(plot, "accuracy", "Accuracy (%)", pct=True))
    ui.show_df(pd.DataFrame(rows))
    st.caption("Accuracy counts 'not enough evidence' as an answer. Wrong and confident = said supported or contradicted and was wrong.")
    if key == "planted_100":
        ui.note("On the planted key a high score shows that errors made on purpose can be found. It is not the accuracy on real plan claims; use the real200 key for that.", "warn")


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
        both["error_type"] = both["error_type"].map(lambda e: PLANTED_NAMES.get(e, e))
        order = [nice(x) for x in _ordered(both["system"].unique())]
        chart = alt.Chart(both).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("error_type:N", title=None, sort=None, axis=alt.Axis(labelLimit=220)), x=alt.X("caught_pct:Q", title="Caught (%)", scale=alt.Scale(domain=[0, 100])),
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


def tab_karnataka(ctx, rm: pd.DataFrame):
    st_ = ctx.store
    ui.section("Planted errors on the Karnataka plans", "The same plans with errors planted in their text, run through the full system.")
    pc = st_.planted_catch()
    pc = pc[pc["source"] == "diff"] if pc is not None and not pc.empty else pd.DataFrame()
    if pc.empty:
        ui.unavailable("planted errors on Karnataka", "No planted-version Karnataka run is loaded, so there is nothing to count.",
                       "<code>python db/load.py --run ka_planted runs/ka_planted</code> after that run has finished")
    else:
        pc = pc.assign(caught_pct=(100 * pc["caught_as_run"] / pc["n"]).round(1))
        pc["lab"] = [f"{int(c)} of {int(m)} ({p:.0f}%)" for c, m, p in zip(pc["caught_as_run"], pc["n"], pc["caught_pct"])]
        base = alt.Chart(pc).encode(y=alt.Y("error_type:N", title=None, sort=None, axis=alt.Axis(labelLimit=220)),
                                    x=alt.X("caught_pct:Q", title="Planted errors caught (%)", scale=alt.Scale(domain=[0, 115]),
                                                 axis=alt.Axis(values=list(range(0, 101, 10)))))
        bars = base.mark_bar(cornerRadiusEnd=3, color=ui.TEAL, size=24).encode(
            tooltip=[alt.Tooltip("error_type:N", title="Error type"), alt.Tooltip("lab:N", title="Caught")])
        text = base.mark_text(align="left", dx=6, fontSize=13, fontWeight="bold", color=ui.NAVY).encode(text="lab:N")
        ui.show_chart((bars + text).properties(height=ui.plot_h(44 * len(pc))))
        tab = pc.rename(columns={"error_type": "Error type", "n": "Planted", "caught_as_run": "Caught", "caught_pct": "Caught (%)"})
        ui.show_df(tab[["Error type", "Planted", "Caught", "Caught (%)"]])
        st.caption("Caught = the planted claim got a contradicted verdict.")

    ui.section("Verifier effect on Karnataka", "ka_normal (with the Verifier) against ka_noverifier, claim by claim.")
    ve = st_.verifier_effect()
    if ve is None or ve.empty:
        ui.unavailable("Verifier effect", "Both ka_normal and ka_noverifier are needed, and the second is not loaded.",
                       "<code>python db/load.py --run ka_noverifier runs/ka_noverifier</code> after that run has finished")
    else:
        n, diff = len(ve), int(ve["differs"].sum())
        ui.cards([{"label": "Verdicts compared", "value": ui.fmt_int(n)}, {"label": "Label changed by the Verifier", "value": ui.fmt_int(diff),
                  "sub": ui.fmt_pct(calc.share(diff, n), 1) + " of verdicts", "tone": "teal"}])
        st.caption("A change shows what the Verifier does, not whether it was right. Accuracy against hand labels is on the 'Karnataka accuracy' tab.")


KA_SYSTEM_NOTE = {"Full system (code check final)": "the full system, with the code rule's answer used where the Judge and the rule disagreed",
                  "Full system (as the run wrote it)": "the full system exactly as the run wrote it",
                  "Code rules only": "the code rules alone, no language model",
                  "Agents without Verifier": "the agents without the Verifier"}


def _ka_chart(sc: pd.DataFrame):
    d = sc.assign(system_name=sc["system"], v=100 * sc["accuracy"])
    d["lab"] = d["v"].map(lambda x: f"{x:.0f}%")
    order = list(d["system_name"])
    base = alt.Chart(d).encode(y=alt.Y("system_name:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
                               x=alt.X("v:Q", title="Accuracy on hand-labelled Karnataka claims (%)", scale=alt.Scale(domain=[0, 100])))
    bars = base.mark_bar(cornerRadiusEnd=3, color=ui.TEAL, size=26).encode(
        tooltip=[alt.Tooltip("system_name:N", title="System"), alt.Tooltip("lab:N", title="Accuracy")])
    text = base.mark_text(align="left", dx=6, fontSize=13, fontWeight="bold", color=ui.NAVY).encode(text="lab:N")
    return (bars + text).properties(height=ui.plot_h(46 * len(d)))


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
    sc = sc[sc["system"] != "Full system (as the run wrote it)"].reset_index(drop=True)  # same numbers as "code check final"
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
                        "Coverage": sc["coverage"].map(lambda x: ui.fmt_pct(100 * x, 0)),
                        "Wrong and confident": sc["wrong_confident"], "Macro-F1": sc["macro_f1"].astype(float).round(3)})
    ui.show_df(tab)
    st.caption("Accuracy counts 'not enough evidence' as an answer when the person also said so. 'Wrong and confident' = the system said supported or "
               "contradicted and the person said something else. Each claim is one row; a claim naming several crops is rolled up (contradicted if any crop is).")


P3_VERSION_NAME = {"A": "A: AI alone", "B": "B: AI + grounding check", "C": "C: AI + grounding + rules (full system)", "D": "D: code rules only (no AI)"}


def _num(df: pd.DataFrame, cols) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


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
    if st_stab is not None and not st_stab.empty:
        s2 = _num(st_stab, ["claims", "all_3_tries_identical", "t0_equals_all_tries"])
        ui.md("<b>Stability</b>: how often the three repeat tries gave the same label.")
        ui.show_df(pd.DataFrame({"Version": s2["version"].map(P3_VERSION_NAME), "Claims": s2["claims"].astype(int),
                                 "All 3 tries identical": [f"{int(a)} ({ui.fmt_pct(100 * a / m, 0)})" for a, m in zip(s2["all_3_tries_identical"], s2["claims"])],
                                 "Same as the temperature-0 answer in all 3": [f"{int(a)} ({ui.fmt_pct(100 * a / m, 0)})" for a, m in zip(s2["t0_equals_all_tries"], s2["claims"])]}))
    st.caption("Confidence = share of the 3 repeat tries that agree with the temperature-0 answer. Wrong and confident = answered, and the person said something else.")


def render(ctx):
    st_ = ctx.store
    ui.header("Model Evaluation", "How the four systems compare on a 300-claim test set, and what the Verifier changes.")
    rm = st_.run_meta()
    preds = st_.eval_predictions()
    preds = preds if preds is not None else pd.DataFrame()
    t1, t2, t4, t5 = st.tabs(["300-claim evaluation", "Karnataka run checks", "Karnataka accuracy", "Phase 3: sure or guessing"])
    with t1:
        tab_eval(ctx, preds, rm if rm is not None else pd.DataFrame())
    with t2:
        tab_karnataka(ctx, rm if rm is not None else pd.DataFrame())
    with t4:
        tab_ka_accuracy(ctx)
    with t5:
        tab_phase3(ctx)
