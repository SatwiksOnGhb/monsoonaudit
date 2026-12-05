"""Small pieces used by more than one page: number helpers, the freshness block, district option lists."""
from __future__ import annotations

import pandas as pd

import calc
import ui


def i(x) -> int:
    return 0 if x is None or pd.isna(x) else int(x)


def f(x):
    return None if x is None or pd.isna(x) else float(x)


def district_options(dt: pd.DataFrame, only_in_run: bool = False) -> dict:
    d = dt[dt["in_run"]] if only_in_run else dt
    d = d.sort_values("district_name")
    return {int(c): str(n) for c, n in zip(d["census_code_2011"], d["district_name"])}


def score_block(row) -> str:
    """The freshness score for one district as one card. The score is never shown without its decided count and confidence."""
    s, c, n = i(row["supported"]), i(row["contradicted"]), i(row["verdicts"])
    nee = i(row["not_enough_evidence"])
    d = calc.decided(s, c)
    fr = f(row["freshness_score"])
    conf = row["confidence"] if isinstance(row["confidence"], str) else None
    if fr is None:
        value = '<span style="color:#6B7F8C">Not scored</span>'
        why = f"Only {d} decided verdict{'s' if d != 1 else ''}; at least {calc.MIN_DECIDED} are needed for a score."
    else:
        value = f"{fr:.1f}"
        why = f"{s} supported ÷ {d} decided (supported + contradicted) × 100"
    nee_share = ui.fmt_pct(calc.share(nee, n), 0) if n else "n/a"
    body = (f'<div class="ma-metric t-teal" style="height:100%"><div class="lab">Freshness score</div><div class="val">{value}</div>'
            f'{ui.gauge(fr)}<div class="sub">{why}</div>'
            f'<div style="margin-top:8px">{ui.conf_pill(conf)}</div>'
            f'<div class="sub" style="margin-top:6px">{nee} of {n} verdicts have not enough evidence ({nee_share}); '
            f'these are left out of the score.</div></div>')
    return body
