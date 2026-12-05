"""Hand-label sheets for the Karnataka run (blind: no system verdicts, no rule thresholds).

Draws 100 checkable Karnataka claims by claim type only (never by what any system said), leaves out claims that are
already in the 300-claim evaluation set, and writes one offline HTML sheet per labeller in the same format as the
team's labelling pilot (guide v0.3): the claim, a raw data printout, the plan page, label buttons, Download CSV.

    python scoring/make_karnataka_label_sheets.py --data data --plans data/plans/Karnataka \
        --run runs/ka_normal --out results/karnataka_labels

Writes label_karnataka_<who>.html (send these) and labelling_key_PRIVATE.csv (item id -> claim id; keep it away from
the labellers). Labellers: P1 and P5 (guide v0.3 section 0); 20 claims are labelled by both (agreement check), the
rest are split between them. P3 adjudicates the overlap.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import glob
import html
import json
import random
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.agents import standin_tools as st  # noqa: E402  (same data reader the systems use)

SEED = 20261206
QUOTA = {"rainfall_normal": 25, "normal_crop": 25, "sowing_window": 20, "recommended_action": 20, "onset_normal": 10}
OVERLAP = {"rainfall_normal": 5, "normal_crop": 5, "sowing_window": 4, "recommended_action": 4, "onset_normal": 2}
MAX_PER_DISTRICT = 6
LABELLERS = ("P1", "P5")
OLD, RECENT = range(1981, 2011), range(2011, 2026)
SEASON_TEXT = {"sw_monsoon": "SW monsoon (Jun-Sep)", "ne_monsoon": "NE monsoon (Oct-Dec)", "winter": "winter (Jan-Feb)",
               "summer": "summer (Mar-May)", "annual": "annual (Jan-Dec)"}


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def esc(x):
    return html.escape(str(x), quote=True)


# ---------------------------------------------------------------- sampling
def sample(claims_dir, run_dir, eval_file, rng):
    have = set()
    for f in glob.glob(str(Path(run_dir) / "karnataka" / "*" / "verdicts_agents.jsonl")):
        for r in read_jsonl(f):
            have.add(r["claim_id"].split("~")[0])
    in_eval = {c["claim_id"] for c in read_jsonl(eval_file)} if eval_file and Path(eval_file).exists() else set()
    pool = defaultdict(list)
    for f in sorted(glob.glob(str(Path(claims_dir) / "*.jsonl"))):
        for c in read_jsonl(f):
            if c["claim_id"] in have and c["claim_id"] not in in_eval and c.get("check_status") == "checkable" \
                    and c.get("state") == "Karnataka":
                pool[c["rule_type"]].append(c)
    chosen, per_district = [], Counter()
    for rt, n in QUOTA.items():
        cand = sorted(pool[rt], key=lambda c: c["claim_id"])
        rng.shuffle(cand)
        got = []
        for c in cand:  # first pass keeps districts balanced, second pass fills the rest
            if len(got) < n and per_district[c["district"]] < MAX_PER_DISTRICT:
                got.append(c); per_district[c["district"]] += 1
        for c in cand:
            if len(got) < n and c not in got:
                got.append(c); per_district[c["district"]] += 1
        chosen += got
    return chosen


def assign(chosen, rng):
    """item id, labellers per item: OVERLAP claims go to both, the rest alternate."""
    by_type = defaultdict(list)
    for c in chosen:
        by_type[c["rule_type"]].append(c)
    out = []
    for rt, lst in by_type.items():
        rng.shuffle(lst)
        for i, c in enumerate(lst):
            who = list(LABELLERS) if i < OVERLAP[rt] else [LABELLERS[i % 2]]
            out.append((c, who))
    rng.shuffle(out)
    return [(f"K{i + 1:03d}", c, who) for i, (c, who) in enumerate(out)]


# ---------------------------------------------------------------- data printouts
def ddmon(doy, year=2001):
    return (dt.date(year, 1, 1) + dt.timedelta(days=int(round(doy)) - 1)).strftime("%d %b")


def grid(cells):
    return '<div class="grid">' + "".join(f"<span>{y}<br><b>{v}</b></span>" for y, v in cells) + "</div>"


def onset_html(code, district):
    per = st._yearly(code, "onset_day", range(1981, 2026))
    if not per:
        return "<p>No rainfall data for this district.</p>"
    med = lambda ys: statistics.median([per[y] for y in ys if y in per]) if any(y in per for y in ys) else None
    mo, mr = med(OLD), med(RECENT)
    cells = [(y, ddmon(per[y], y) if y in per else "none") for y in range(1981, 2026)]
    return (f"<p>Observed monsoon onset in {esc(district)} each year (first day from 1 June with at least 20 mm of rain "
            f"over 3 days; IMD gridded rainfall). Because the count starts on 1 June, onset is never before 1 June. "
            f"'none' = no such spell by 30 September.</p>"
            f"<p>Median 1981–2010: <b>{ddmon(mo) if mo else '-'}</b> · Median 2011–2025: <b>{ddmon(mr) if mr else '-'}</b></p>"
            + grid(cells))


def rain_html(code, district, claim):
    season, metric = claim["season"], claim["metric"]
    measure = f"{season}_rainfall" if metric == "rainfall_mm" else f"{season}_rainy_days"
    per = st._yearly(code, measure, range(1981, 2026))
    if not per:
        return "<p>No rainfall data for this district.</p>"
    mean = lambda ys: round(statistics.mean([per[y] for y in ys if y in per]), 1) if any(y in per for y in ys) else None
    if metric == "rainfall_mm":
        what = f"{SEASON_TEXT[season]} rainfall total (mm), each year (IMD gridded daily rainfall, district average)."
        cells = [(y, f"{per[y]:.0f}" if y in per else "-") for y in range(1981, 2026)]
    else:
        what = f"{SEASON_TEXT[season]} rainy days (≥ 2.5 mm), each year (IMD gridded daily rainfall, district average)."
        cells = [(y, f"{per[y]:.0f}" if y in per else "-") for y in range(1981, 2026)]
    return (f"<p>{what} The plan may define the season slightly differently; the printout uses the dates in brackets.</p>"
            f"<p>Mean 1981–2010: <b>{mean(OLD)}</b> · Mean 2011–2025: <b>{mean(RECENT)}</b></p>" + grid(cells))


def _fmt(v):
    return "no rows" if v is None else f"{v:,.0f}"


def crop_html(code, claim, names):
    kh, al = st._crop_table(code, "Kharif"), st._crop_table(code, None)
    o, r = range(2010, 2013), range(2020, 2023)
    rows = []
    for crop in names:
        yrs = sorted(y for y in al if al[y].get(crop, 0) > 0)
        series = ", ".join(f"{y}: {al[y][crop]:,.0f}" for y in sorted(al) if crop in al[y])
        last = f"{yrs[-1]}–{(yrs[-1] + 1) % 100:02d}" if yrs else "-"
        rows.append(f"<tr><th>{esc(crop)}</th><td>{_fmt(st._mean_area(kh, crop, o))}</td><td>{_fmt(st._mean_area(kh, crop, r))}</td>"
                    f"<td>{_fmt(st._mean_area(al, crop, o))}</td><td>{_fmt(st._mean_area(al, crop, r))}</td>"
                    f"<td>{len(yrs)} yrs, last {last}<details><summary>by year (all seasons)</summary><small>{series or 'no rows'}</small></details></td></tr>")
    top = []
    for crop in {c for y in r for c in al.get(y, {})}:
        top.append((st._mean_area(al, crop, r) or 0, crop))
    top = sorted(top, reverse=True)[:10]
    if claim["claim_type"] == "crop_area":
        intro = (f"<p>Plan figure: {claim['value']} '000 ha = {claim['value'] * 1000:,.0f} ha"
                 f"{' (plan reference year ' + esc(claim['ref_year']) + ')' if claim.get('ref_year') else ''}. "
                 f"Area of this crop in the district crop statistics (ha). 'Kharif' includes whole-year crops; "
                 f"'All seasons' adds rabi and summer.</p>")
    else:
        intro = ("<p>Area of the recommended crops in this district (district crop statistics, ha). 'Kharif' includes "
                 "whole-year crops; 'All seasons' adds rabi and summer.</p>")
    head = ("<tr><th>Crop (data name)</th><th>Kharif 2010–12</th><th>Kharif 2020–22</th><th>All seasons 2010–12</th>"
            "<th>All seasons 2020–22</th><th>Years recorded</th></tr>")
    t10 = ", ".join(f"{esc(c)} {v:,.0f}" for v, c in top)
    return (intro + "<table>" + head + "".join(rows) + "</table>"
            f"<details><summary>The district's 10 largest crops, all seasons 2020–22 (ha)</summary><small>{t10}</small></details>")


def printout(code, claim):
    district = claim["district"]
    st._CTX["dir"] = ARGS.data_p2
    rt = claim["rule_type"]
    if rt in ("onset_normal", "sowing_window"):
        return onset_html(code, district)
    if rt == "rainfall_normal":
        return rain_html(code, district, claim)
    names = claim.get("rule_crops") or []
    if not names:
        return "<p>No crop of this statement has a name in the crop statistics.</p>"
    return crop_html(code, claim, names)


# ---------------------------------------------------------------- plan page images
_PAGES: dict = {}


def page_img(plans_dir, plan_id, page):
    key = (plan_id, page)
    if key in _PAGES:
        return _PAGES[key]
    pdf = Path(plans_dir) / (plan_id.split("/", 1)[1] + ".pdf")
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", "85", "-jpeg", "-jpegopt", "quality=72",
                        str(pdf), f"{d}/p"], check=True, capture_output=True)
        f = sorted(Path(d).glob("p-*.jpg"))[0]
        _PAGES[key] = "data:image/jpeg;base64," + base64.b64encode(f.read_bytes()).decode()
    return _PAGES[key]


def _quote_score(pdf, page, quote):
    """Share of the quote's words that appear on a PDF page (text layer); 0 if the page has none."""
    import re
    words = re.findall(r"[a-z]+|\d+", quote.lower())
    txt = subprocess.run(["pdftotext", "-layout", "-f", str(page), "-l", str(page), str(pdf), "-"],
                         capture_output=True, text=True).stdout.lower()
    return sum(w in txt for w in words) / max(1, len(words))


def pages_to_show(plans_dir, claim):
    """The claim's own page; if its text is not on that page but is on a neighbour, show the neighbour too."""
    pdf = Path(plans_dir) / (claim["plan_id"].split("/", 1)[1] + ".pdf")
    q = " ".join(x for x in claim.get("quote_parts") or [] if x) or claim["statement"]
    page = claim["page"]
    if page < 1 or _quote_score(pdf, page, q) >= 0.7:
        return [page]
    extra = [p for p in (page - 1, page + 1) if p >= 1 and _quote_score(pdf, p, q) >= 0.9]
    return [page] + extra[:1]


# ---------------------------------------------------------------- html
def item_html(item_id, claim, plans_dir):
    code = int(claim["census_code_2011"])
    pages = pages_to_show(plans_dir, claim)
    imgs = "".join(f'<details><summary>Plan page {p} (PDF){" - the statement may be on this page" if p != claim["page"] else ""}</summary>'
                   f'<img loading="lazy" alt="plan page {p}" src="{page_img(plans_dir, claim["plan_id"], p)}"></details>' for p in pages)
    return (f'<section class="item" data-id="{item_id}"><h2>{item_id} · Karnataka / {esc(claim["district"])} · plan page {claim["page"]}</h2>'
            f'<div class="stmt">{esc(claim["statement"])}</div><div class="ev">{printout(code, claim)}</div>' + imgs +
            '<div class="ctl"><button class="lb" data-v="supported">Supported</button><button class="lb" data-v="contradicted">Contradicted</button>'
            '<button class="lb" data-v="not_enough_evidence">Not enough evidence</button><label><input type="checkbox" class="pm"> Claim ≠ PDF</label>'
            '<select><option value="">confidence</option><option>high</option><option>medium</option><option>low</option></select>'
            '<label>seconds <input class="t" size="4"></label><textarea placeholder="Contradicted: what the data shows. Not enough evidence: why. '
            'Claim ≠ PDF: how."></textarea></div></section>')


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder with processed/claims and p2_karnataka")
    ap.add_argument("--plans", default="data/plans/Karnataka")
    ap.add_argument("--run", default="runs/ka_normal", help="only claims this run gave a verdict for are sampled")
    ap.add_argument("--out", default="results/karnataka_labels")
    ARGS = ap.parse_args()
    ARGS.data_p2 = str(Path(ARGS.data) / "p2_karnataka")
    rng = random.Random(SEED)
    chosen = sample(Path(ARGS.data) / "processed" / "claims", ARGS.run,
                    Path(ARGS.data) / "processed" / "eval" / "eval_claims_draft.jsonl", rng)
    items = assign(chosen, rng)
    out = Path(ARGS.out)
    out.mkdir(parents=True, exist_ok=True)
    tpl = (Path(__file__).parent / "label_sheet_template.html").read_text(encoding="utf-8")
    for who in LABELLERS:
        mine = [(i, c) for i, c, w in items if who in w]
        random.Random(SEED + sum(map(ord, who))).shuffle(mine)
        body = "".join(item_html(i, c, ARGS.plans) for i, c in mine)
        title = f"Karnataka labelling — {len(mine)} claims ({who})"
        page = (tpl.replace("{{TITLE}}", title).replace("{{KEY}}", f"label_karnataka_{who}_20261206")
                .replace("{{N}}", str(len(mine))).replace("{{FILE}}", f"karnataka_{who}").replace("{{ITEMS}}", body))
        (out / f"label_karnataka_{who}.html").write_text(page, encoding="utf-8")
        print(who, len(mine), "items,", round(len(page) / 1e6, 1), "MB")
    with open(out / "labelling_key_PRIVATE.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "claim_id", "rule_type", "district", "page", "labellers"])
        for i, c, who in sorted(items):
            w.writerow([i, c["claim_id"], c["rule_type"], c["district"], c["page"], ";".join(who)])
    print(Counter(c["rule_type"] for _, c, _ in items), "districts:", len({c["district"] for _, c, _ in items}),
          "both-labelled:", sum(len(w) == 2 for _, _, w in items))


if __name__ == "__main__":
    main()
