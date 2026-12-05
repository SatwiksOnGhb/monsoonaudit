"""P5 steps 1-3: score the 4 systems on every P3 key, then the planted errors (incl. code-final numbers).

    python -m p4_eval.score_final --run runs/30sep --keys data/p3_keys --out results/eval_30sep

Real-claim results (final labels, gold56, agreed22, P1, P2) and the planted-error results are written
separately. "key_300" is P3's full 300-claim key (200 real + 100 planted); it is shown for completeness,
the headline is real200 (= final_labels_real.csv).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .evaluate import _aligned, _first_run, evaluate_planted, evaluate_real
from .from_p3 import human_from, planted_from
from .schemas import SYSTEMS, load_human_labels, load_planted, load_predictions, normalize_label
from .stats import bootstrap_ci, compare_all, holm, mcnemar_exact

KEYS = {  # name -> file
    "real200": "final_labels_real.csv",
    "gold56": "answer_key_real_gold56.csv",
    "agreed22": "answer_key_real_agreed.csv",
    "P1_128": "answer_key_real_P1.csv",
    "P2_128": "answer_key_real_P2.csv",
    "key_300": "answer_key_300.csv",
}


def key_as_human(path: Path) -> pd.DataFrame:
    k = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    out = k.rename(columns={"eval_id": "claim_id", "label": "final_label"})
    cols = [c for c in ("claim_id", "claim_type", "final_label", "basis") if c in out.columns]
    return out[cols]


def code_final_labels(verdicts: Path) -> pd.DataFrame:
    """E4 labels per eval_id as the runner writes them, and with the code rule check as the final word on
    claims the Verifier left 'disputed' (the Judge refused 3 times, so the run says not_enough_evidence)."""
    rows = [json.loads(l) for l in verdicts.read_text(encoding="utf-8").splitlines() if l.strip()]
    groups: dict = {}
    for v in rows:
        orig = v["label"]
        final = orig
        if v.get("verifier") == "disputed" and v.get("rule_checks"):
            final = v["rule_checks"][-1]["rules"]
        groups.setdefault(v["eval_id"], []).append((orig, final, v.get("verifier")))

    def agg(labels):
        if any(x == "contradicted" for x in labels):
            return "contradicted"
        return "supported" if all(x == "supported" for x in labels) else "not_enough_evidence"

    return pd.DataFrame([{"claim_id": e, "label_run": agg([o for o, _, _ in g]),
                          "label_code_final": agg([f for _, f, _ in g]),
                          "n_disputed": sum(vv == "disputed" for _, _, vv in g)} for e, g in groups.items()])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/30sep")
    ap.add_argument("--keys", default="data/p3_keys")
    ap.add_argument("--out", default="results/eval_30sep")
    a = ap.parse_args(argv)
    run, keys, out = Path(a.run), Path(a.keys), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((run / "run_info.json").read_text())
    preds = load_predictions(run / "predictions.csv")
    es = pd.read_csv(keys / "eval_set_draft.csv", dtype=str, encoding="utf-8-sig")

    # ---- real claims, one folder per key ----
    allsum, alltests = [], []
    for name, fn in KEYS.items():
        human = key_as_human(keys / fn)
        d = out / f"real_{name}"
        d.mkdir(exist_ok=True)
        human.to_csv(d / "human_labels.csv", index=False)
        h = load_human_labels(d / "human_labels.csv")
        s = evaluate_real(preds, h, d)
        s.insert(0, "key", name)
        s.insert(1, "n_claims", len(h))
        s.insert(2, "gold_supported/contradicted/nee",
                 "/".join(str(int((h["final_label"] == l).sum())) for l in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT")))
        allsum.append(s)
        t = pd.read_csv(d / "pairwise_tests.csv")
        t.insert(0, "key", name)
        alltests.append(t)
    pd.concat(allsum).to_csv(out / "real_summary_all_keys.csv", index=False)
    pd.concat(alltests).to_csv(out / "real_pairwise_all_keys.csv", index=False)

    # sanity: real200 key equals the real rows of key_300 and of the eval set
    k300 = key_as_human(keys / KEYS["key_300"]).set_index("claim_id")["final_label"]
    r200 = key_as_human(keys / KEYS["real200"]).set_index("claim_id")["final_label"]
    assert (k300.loc[r200.index] == r200).all(), "key_300 and final_labels_real disagree"
    human_from(pd.read_csv(keys / KEYS["real200"], dtype=str), es)  # raises if a label sits on the wrong claim

    # ---- planted errors ----
    planted = planted_from(es)
    planted.to_csv(out / "planted.csv", index=False)
    pl = load_planted(out / "planted.csv")
    pe = evaluate_planted(preds, pl, out)

    first = _first_run(preds)
    ids = pl["claim_id"].tolist()
    exp = pl.set_index("claim_id")["expected_label"].map(normalize_label).loc[ids].to_numpy()
    by_sys = {s: _aligned(first, ids, s) for s in SYSTEMS}
    # code-final E4
    cf = code_final_labels(run / "E4/eval/verdicts_agents.jsonl").set_index("claim_id")
    e4 = first[first["system"] == "E4_full"].set_index("claim_id")["label"]
    mism = [c for c in cf.index if normalize_label(cf.loc[c, "label_run"]) != e4.loc[c]]
    assert not mism, f"verdict files and predictions.csv disagree on {mism[:5]}"
    by_sys["E4_code_final"] = np.array([normalize_label(cf.loc[c, "label_code_final"]) for c in ids])

    rows = []
    for s, p in by_sys.items():
        caught = p == exp
        lo, hi = M.clopper_pearson(int(caught.sum()), len(ids))
        rows.append({"system": s, "n": len(ids), "caught": int(caught.sum()), "catch_rate": float(caught.mean()),
                     "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).to_csv(out / "planted_catch_with_code_final.csv", index=False)
    et = pl.set_index("claim_id").loc[ids, "error_type"].to_numpy()
    by_type = []
    for s, p in by_sys.items():
        for t in sorted(set(et)):
            m = et == t
            by_type.append({"system": s, "error_type": t, "n": int(m.sum()), "caught": int((p[m] == exp[m]).sum())})
    pd.DataFrame(by_type).to_csv(out / "planted_catch_by_type_with_code_final.csv", index=False)

    mc = compare_all(exp, {s: by_sys[s] for s in SYSTEMS})  # McNemar on caught/missed + Holm
    extra = {}
    for s in SYSTEMS:
        if s != "E4_full":
            r = mcnemar_exact(exp, by_sys["E4_code_final"], by_sys[s])
            extra[f"E4_code_final vs {s}"] = r
    adj = holm({k: v["p"] for k, v in extra.items()})
    mcdf = pd.DataFrame(mc)
    mcdf.to_csv(out / "planted_pairwise_tests.csv", index=False)
    pd.DataFrame([{"pair": k, **v, "p_holm": adj[k]} for k, v in extra.items()]).to_csv(
        out / "planted_pairwise_code_final.csv", index=False)

    cf.to_csv(out / "e4_code_final_labels.csv")
    (out / "run_info.json").write_text(json.dumps({**info, "preds": str(run / "predictions.csv")}, indent=2))
    print("model:", info["model"], "| onset:", info["onset"])
    pd.set_option("display.width", 200)
    print(pd.concat(allsum)[["key", "n", "system", "macro_f1", "macro_f1_ci", "accuracy", "accuracy_ci"]].to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
