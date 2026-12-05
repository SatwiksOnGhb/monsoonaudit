"""TEMPORARY stand-in for Person 2's evidence tools, built on Person 1's pilot CSV export.

NOT Person 2's work and NOT for paper results. It exists only so the agent loop can be tried on
real numbers before Person 2's registry arrives. It follows the tool rules written in the team plan.
Delete it (or set AGENT_TOOLS=real) once src/tools/registry.py exists.

Known gaps, inherited from the data:
- Rainfall covers 2016-2025 only, so anything needing 1981-2010 (compare_periods old period,
  deficient_years, drought_shift) returns value=None with a note.
- p-values are NOT corrected across districts (Person 2's precompute does that); p_adj = raw p.

Data: AGENT_STANDIN_DATA (default data/person1_pilot) with daily_rainfall.csv and crop_records.csv,
and data/district_crosswalk.csv for census_code_2011 -> data district name.
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import os
import re
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

SOURCE = "standin_person1_csv (temporary, not Person 2)"
_CTX: dict = {"dir": None, "source": None}  # set per call() by the adapter (p2 backend)
OLD_CROP, RECENT_CROP = (2010, 2012), (2020, 2022)
DRY_MM, HEAVY_MM = 2.5, 64.5
# Product forms that repeat a crop's area (Arecanut vs "Arcanut (Processed)", Cashewnut Raw/Processed).
DUPLICATE_FORMS = re.compile(r"\(processed\)|\(raw\)|\bprocessed\b|\braw\b", re.I)

# Plan crop names -> crop data names. Person 3's contracts/crop_names.csv is the real source.
CROP_ALIASES = {
    "paddy": "Rice", "rice": "Rice", "redgram": "Arhar/Tur", "tur": "Arhar/Tur", "pigeonpea": "Arhar/Tur",
    "arhartur": "Arhar/Tur", "horsegram": "Horse-Gram", "fingermillet": "Ragi", "ragi": "Ragi",
    "greengram": "Moong(Green Gram)", "moong": "Moong(Green Gram)", "blackgram": "Urad", "urad": "Urad",
    "cowpea": "Cowpea(Lobia)", "sorghum": "Jowar", "jowar": "Jowar", "pearlmillet": "Bajra", "bajra": "Bajra",
    "bengalgram": "Gram", "chickpea": "Gram", "gram": "Gram", "cotton": "Cotton(Lint)", "castor": "Castor Seed",
    "niger": "Niger Seed", "mustard": "Rapeseed &Mustard", "soybean": "Soyabean", "soyabean": "Soyabean",
    "sesame": "Sesamum", "sesamum": "Sesamum", "gingelly": "Sesamum", "chilli": "Dry Chillies",
    "chillies": "Dry Chillies", "maize": "Maize", "groundnut": "Groundnut", "sunflower": "Sunflower",
    "sugarcane": "Sugarcane", "turmeric": "Turmeric", "coconut": "Coconut", "arecanut": "Arecanut",
    "foxtailmillet": "Small Millets", "littlemillet": "Small Millets", "smallmillets": "Small Millets",
    "kodomillet": "Small Millets", "korra": "Small Millets", "navane": "Small Millets", "samai": "Small Millets", "fieldbean": "Peas & Beans (Pulses)",
    "avare": "Peas & Beans (Pulses)", "wheat": "Wheat", "safflower": "Safflower", "banana": "Banana",
}


def _key(s: str) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower())


def _data_dir() -> Path:
    return Path(_CTX["dir"] or os.environ.get("AGENT_STANDIN_DATA", "data/person1_pilot"))


def _csv(path: Path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def code_to_name() -> dict[int, str]:
    """census code -> district key used in this data's CSVs: district_keys.csv if the data folder has one
    (eval data, keyed by code), else the crosswalk's crop-data district name."""
    return _names_at(str(_data_dir()))


@lru_cache(maxsize=4)
def _names_at(d: str) -> dict[int, str]:
    keys = Path(d) / "district_keys.csv"
    out = {}
    if keys.exists():
        for r in _csv(keys):
            out[int(r["census_code_2011"])] = r["key"]
        return out
    cw = Path(os.environ.get("AGENT_CROSSWALK", "data/district_crosswalk.csv"))
    for r in _csv(cw):
        try:
            out[int(r["census_code_2011"])] = r["crop_district"]
        except (KeyError, ValueError):
            pass
    return out


def _rain() -> dict[str, dict[dt.date, float]]:
    return _rain_at(str(_data_dir()))


@lru_cache(maxsize=4)
def _rain_at(d: str) -> dict[str, dict[dt.date, float]]:
    out: dict[str, dict] = defaultdict(dict)
    for r in _csv(Path(d) / "daily_rainfall.csv"):
        if r["rainfall_mm"] not in ("", None):
            out[r["district_name"]][dt.date.fromisoformat(r["log_date"])] = float(r["rainfall_mm"])
    return dict(out)


def _crops() -> dict[str, list[dict]]:
    return _crops_at(str(_data_dir()))


@lru_cache(maxsize=4)
def _crops_at(d: str) -> dict[str, list[dict]]:
    out: dict[str, list] = defaultdict(list)
    for r in _csv(Path(d) / "crop_records.csv"):
        if DUPLICATE_FORMS.search(r["crop_name"]):  # e.g. "Arcanut (Processed)" repeats Arecanut's area
            continue
        try:
            area = float(r["area"])
        except (TypeError, ValueError):
            continue
        out[r["district_name"]].append({"year": int(r["crop_year"][:4]), "crop": r["crop_name"].strip(),
                                        "season": r["season"].strip(), "area": area})
    return dict(out)


def _p2_map(name: str) -> str | None:
    """Person 2's crop-name mapper (src/p2/crop_mapping.py), if available."""
    try:
        import sys
        src = str(Path(__file__).resolve().parents[1])
        if src not in sys.path:
            sys.path.insert(0, src)
        from p2.crop_mapping import map_crop_name
        return map_crop_name(str(name))[0]
    except Exception:
        return None


@lru_cache(maxsize=1)
def code_to_state() -> dict[int, str]:
    cw = Path(os.environ.get("AGENT_CROSSWALK", "data/district_crosswalk.csv"))
    out = {}
    for r in _csv(cw):
        try:
            out[int(r["census_code_2011"])] = r["state"].strip()
        except (KeyError, ValueError):
            pass
    return out


def _state_recent(state: str) -> set | None:
    """Crops with positive area anywhere in the state in 2011-2022, or None if this data has no state list."""
    return _state_recent_at(str(_data_dir())).get(state) if _state_recent_at(str(_data_dir())) else None


@lru_cache(maxsize=4)
def _state_recent_at(d: str) -> dict:
    f = Path(d) / "state_crops_recent.csv"
    if not f.exists():
        return {}
    out: dict = defaultdict(set)
    for r in _csv(f):
        if not DUPLICATE_FORMS.search(r["crop_name"]):
            out[r["state"].strip()].add(r["crop_name"].strip())
    return dict(out)


def _resolve(name: str, names: set) -> str | None:
    if name in names:
        return name
    p2 = _p2_map(name)  # Person 2's mapping first; it maps a few names (Korra, Lab-Lab) the data lacks
    if p2 in names:
        return p2
    want = CROP_ALIASES.get(_key(name))
    if want in names:
        return want
    k = _key(name)
    hits = [n for n in names if _key(n) == k]
    return hits[0] if hits else None


def crop_name(name: str, district: str) -> str | None:
    names = {r["crop"] for r in _crops().get(district, [])}
    if name in names:
        return name
    p2 = _p2_map(name)  # Person 2's mapping first; it maps a few names (Korra, Lab-Lab) the data lacks
    if p2 in names:
        return p2
    want = CROP_ALIASES.get(_key(name))
    if want in names:
        return want
    k = _key(name)
    hits = [n for n in names if _key(n) == k]
    return hits[0] if hits else None


# ---------------- rainfall helpers ----------------
def _days(y, m1, d1, m2, d2):
    d, end = dt.date(y, m1, d1), dt.date(y, m2, d2)
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


def _season_total(rain, y, m1=6, d1=1, m2=9, d2=30):
    days = list(_days(y, m1, d1, m2, d2))
    vals = [rain[d] for d in days if d in rain]
    if len(vals) < 0.9 * len(days):  # >10% missing -> skip year
        return None
    return sum(vals)


ONSET_NEEDS_NO_DRY_SPELL = False  # rules v2: onset = monsoon ARRIVAL (what plans state), no dry-spell test


def _onset(rain, y) -> dt.date | None:
    for d in _days(y, 6, 1, 9, 30):  # 1 June to the end of the SW monsoon (30 Sep)
        three = [rain.get(d + dt.timedelta(i)) for i in range(3)]
        if None in three or sum(three) < 20:
            continue
        if not ONSET_NEEDS_NO_DRY_SPELL:
            return d
        nxt = [rain.get(d + dt.timedelta(i)) for i in range(3, 33)]
        run, bad = 0, False
        for v in nxt:
            run = run + 1 if (v is not None and v < DRY_MM) else 0
            if run >= 7:
                bad = True
                break
        if not bad:
            return d
    return None


def _dry_spells(rain, y, min_days):
    start = _onset(rain, y) or dt.date(y, 7, 1)
    days = [d for d in _days(y, start.month, start.day, 9, 30)]
    if sum(d in rain for d in days) < 0.9 * len(days):
        return None
    n, run = 0, 0
    for d in days:
        if rain.get(d, 0.0) < DRY_MM:
            run += 1
        else:
            n += run >= min_days
            run = 0
    return n + (run >= min_days)


# Seasons as the plans state them: (start month, start day, end month, end day); Feb end set per year.
SEASONS = {"sw_monsoon": (6, 1, 9, 30), "ne_monsoon": (10, 1, 12, 31), "winter": (1, 1, 2, 28),
           "summer": (3, 1, 5, 31), "annual": (1, 1, 12, 31)}
RAIN_MEASURES = ([f"{s}_rainfall" for s in SEASONS] + [f"{s}_rainy_days" for s in SEASONS])
MIN_OLD_YEARS, MIN_RECENT_YEARS = 10, 5  # decision rules v2


def _bounds(season, y):
    m1, d1, m2, d2 = SEASONS[season]
    if m2 == 2:
        d2 = 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28
    return m1, d1, m2, d2


def _rainy_days(rain, y, season):
    days = list(_days(y, *_bounds(season, y)))
    if sum(d in rain for d in days) < 0.9 * len(days):
        return None
    return sum(rain[d] >= DRY_MM for d in days if d in rain)


def _yearly(code, measure, years, min_days=7):
    rain = _rain().get(code_to_name().get(code, ""), {})
    out = {}
    for y in years:
        if measure == "seasonal_rainfall":
            v = _season_total(rain, y)
        elif measure == "annual_rainfall":
            v = _season_total(rain, y, 1, 1, 12, 31)
        elif measure.endswith("_rainfall") and measure[:-9] in SEASONS:
            v = _season_total(rain, y, *_bounds(measure[:-9], y))
        elif measure.endswith("_rainy_days") and measure[:-11] in SEASONS:
            v = _rainy_days(rain, y, measure[:-11])
        elif measure == "onset_day":
            o = _onset(rain, y)
            v = o.timetuple().tm_yday if o else None
        elif measure == "dry_spells":
            v = _dry_spells(rain, y, min_days)
        elif measure == "heavy_rain_days":
            days = list(_days(y, 6, 1, 9, 30))
            v = sum(rain[d] >= HEAVY_MM for d in days if d in rain) if sum(d in rain for d in days) >= 0.9 * len(days) else None
        else:
            raise ValueError(f"unknown measure {measure}")
        if v is not None:
            out[y] = round(float(v), 1)
    return out


def _doy_ddmm(doy: float, year=2001) -> str:
    return (dt.date(year, 1, 1) + dt.timedelta(days=int(round(doy)) - 1)).strftime("%d-%m")


# ---------------- stats (no extra libraries) ----------------
def _ncdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def mann_kendall(xs: list[float]):
    n = len(xs)
    if n < 4:
        return None, None
    s = sum((xs[j] > xs[i]) - (xs[j] < xs[i]) for i in range(n) for j in range(i + 1, n))
    var = n * (n - 1) * (2 * n + 5) / 18
    z = 0 if s == 0 else (s - 1) / math.sqrt(var) if s > 0 else (s + 1) / math.sqrt(var)
    p = 2 * (1 - _ncdf(abs(z)))
    trend = "no trend" if p >= 0.05 else ("increasing" if z > 0 else "decreasing")
    return round(p, 4), trend


def sen_slope(ys: list[int], xs: list[float]):
    sl = [(xs[j] - xs[i]) / (ys[j] - ys[i]) for i in range(len(xs)) for j in range(i + 1, len(xs)) if ys[j] != ys[i]]
    return round(statistics.median(sl), 1) if sl else None


def mann_whitney_p(a: list[float], b: list[float]):
    """Two-sided Mann-Whitney U. Uses scipy (as Person 2 does) when installed, else a normal approximation."""
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        return None
    try:
        from scipy import stats
        return round(float(stats.mannwhitneyu(b, a, alternative="two-sided").pvalue), 4)
    except ImportError:
        pass
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks, i = [0.0] * len(allv), 0
    ties = []
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        ties.append(j - i + 1)
        i = j + 1
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u = r1 - n1 * (n1 + 1) / 2
    n = n1 + n2
    var = n1 * n2 / 12 * ((n + 1) - sum(t ** 3 - t for t in ties) / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u - n1 * n2 / 2) / math.sqrt(var)
    return round(2 * (1 - _ncdf(abs(z))), 4)


# ---------------- crop helpers ----------------
def _crop_table(code, season):
    """{year: {crop: area}} following the plan's rule: Total row if it exists, else sum seasons, never both."""
    rows = _crops().get(code_to_name().get(code, ""), [])
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))  # year -> crop -> season -> area
    for r in rows:
        by[r["year"]][r["crop"]][r["season"]] += r["area"]
    out = {}
    for y, crops in by.items():
        out[y] = {}
        for c, seas in crops.items():
            if season in (None, "", "Total"):
                out[y][c] = seas["Total"] if "Total" in seas else sum(v for s, v in seas.items() if s != "Total")
            elif season in seas:
                out[y][c] = seas[season]
            elif season == "Kharif" and "Whole Year" in seas:  # whole-year crops count in kharif listings
                out[y][c] = seas["Whole Year"]
    return out


def _mean_area(table, crop, years):
    covered = [y for y in years if y in table and table[y]]
    if not covered:
        return None
    return statistics.mean(table[y].get(crop, 0.0) for y in covered)


# ---------------- the 11 tools ----------------
def call(name: str, args: dict, data_dir: str | None = None, source: str | None = None) -> dict:
    """data_dir/source: used by the p2 backend; default is Person 1's pilot export."""
    _CTX["dir"], _CTX["source"] = data_dir, source
    try:
        return _call(name, args)
    finally:
        _CTX["dir"] = _CTX["source"] = None


def _call(name: str, args: dict) -> dict:
    a = dict(args)
    code = int(a.get("code", a.get("census_code_2011")))
    dname = code_to_name().get(code)
    if not dname or (dname not in _rain() and dname not in _crops()):
        return _out(name, code, a, None, "", [], "no data for district in pilot export")

    if name in ("seasonal_rainfall", "annual_rainfall", "heavy_rain_days"):
        per = _yearly(code, name, range(int(a["first_year"]), int(a["last_year"]) + 1))
        if not per:
            return _out(name, code, a, None, "mm", [], "no rainfall data for these years")
        units = "days/year" if name == "heavy_rain_days" else "mm"
        return _out(name, code, a, {"mean": round(statistics.mean(per.values()), 1), "per_year": per},
                    units, sorted(per))
    if name == "monsoon_onset":
        per = _yearly(code, "onset_day", range(int(a["first_year"]), int(a["last_year"]) + 1))
        if not per:
            return _out(name, code, a, None, "date", [], "no onset found / no data for these years")
        med = statistics.median(per.values())
        return _out(name, code, a, {"median": _doy_ddmm(med), "median_doy": round(med, 1),
                                    "per_year": {y: _doy_ddmm(d, y) for y, d in per.items()}},
                    "date", sorted(per))
    if name == "dry_spells":
        per = _yearly(code, "dry_spells", range(int(a["first_year"]), int(a["last_year"]) + 1),
                      int(a.get("min_days", 7)))
        if not per:
            return _out(name, code, a, None, "spells/year", [], "no rainfall data for these years")
        return _out(name, code, a, {"mean": round(statistics.mean(per.values()), 1), "per_year": per},
                    "spells/year", sorted(per))
    if name == "deficient_years":
        base = _yearly(code, "seasonal_rainfall", range(1981, 2011))
        if len(base) < 20:
            return _out(name, code, a, None, "years", [], "needs 1981-2010 rainfall; pilot export starts 2016")
        mean = statistics.mean(base.values())
        allv = _yearly(code, "seasonal_rainfall", range(1981, 2026))
        d = [y for y, v in allv.items() if v <= 0.8 * mean]
        return _out(name, code, a, {"years": d, "count": len(d)}, "years", [1981, 2025])

    if name == "top_crops":
        season = a.get("season", "Total")
        table = _crop_table(code, season)
        years = range(int(a["first_year"]), int(a["last_year"]) + 1)
        crops = {c for y in years for c in table.get(y, {})}
        means = {c: _mean_area(table, c, years) for c in crops}
        means = {c: m for c, m in means.items() if m}
        if not means:
            return _out(name, code, a, None, "ha", [], "no crop rows for these years/season")
        rank = [{"rank": i + 1, "crop": c, "area_ha": round(m, 1)}
                for i, (c, m) in enumerate(sorted(means.items(), key=lambda kv: (-kv[1], kv[0])))]
        return _out(name, code, a, {"ranking": rank[:15], "n_crops": len(rank)}, "ha",
                    [y for y in years if y in table])
    if name in ("crop_area_change", "crop_trend", "drought_shift"):
        crop = crop_name(a.get("crop", ""), dname)
        state_crops = _state_recent(code_to_state().get(code, ""))
        if crop is None:
            if state_crops is None:
                return _out(name, code, a, None, "", [], f"crop {a.get('crop')!r} never recorded in district")
            in_state = _resolve(a.get("crop", ""), state_crops)
            if in_state:  # rules v2: the state grows it after 2010, this district never does
                return _out(name, code, a, None, "", [], f"crop {in_state!r} never recorded in district "
                                                         "(grown elsewhere in the state 2010-2022)")
            return _out(name, code, a, None, "", [], f"crop {a.get('crop')!r}: no data after 2010 in the state "
                                                     "(missing data)")
        if state_crops is not None and crop not in state_crops:  # e.g. mango, tomato: state data stops ~2003
            return _out(name, code, a, None, "", [], f"crop {crop!r}: no data after 2010 in the state (missing data)")
        table = _crop_table(code, a.get("season", "Total"))
        if name == "crop_area_change":
            old = _mean_area(table, crop, range(OLD_CROP[0], OLD_CROP[1] + 1))
            new = _mean_area(table, crop, range(RECENT_CROP[0], RECENT_CROP[1] + 1))
            if not old or new is None:
                return _out(name, code, a, None, "%", [], "crop absent in old window for this season")
            if not any(crop in table.get(y, {}) for y in range(RECENT_CROP[0], RECENT_CROP[1] + 1)):
                # rules v2: no rows in 2020-2022 is a fall to zero only if the state still grows the crop
                if state_crops is None or crop not in state_crops:
                    return _out(name, code, a, None, "%", [], f"crop {crop!r}: no data after 2010 in the state "
                                                              "(missing data)")
            full = _crop_table(code, "Total")
            rec_11_22 = any(full.get(y, {}).get(crop, 0) > 0 for y in range(2011, 2023))
            return _out(name, code, a, {"crop": crop, "old_mean_ha": round(old, 1), "recent_mean_ha": round(new, 1),
                                        "change_pct": round(100 * (new - old) / old, 1),
                                        "recorded_2011_2022": rec_11_22}, "%", [2010, 2022])
        if name == "crop_trend":
            ys = sorted(y for y in table if 1997 <= y <= 2022)
            xs = [table[y].get(crop, 0.0) for y in ys]
            p, trend = mann_kendall(xs)
            if p is None:
                return _out(name, code, a, None, "ha/year", [], "too few years")
            return _out(name, code, a, {"crop": crop, "sen_slope_ha_per_year": sen_slope(ys, xs), "p_value": p,
                                        "trend": trend}, "ha/year", [ys[0], ys[-1]])
        # drought_shift (Person 2's method): crop's share of total area in deficient years minus normal years
        base = _yearly(code, "seasonal_rainfall", range(1981, 2011))
        if len(base) < 20:
            return _out(name, code, a, None, "pp", [], "needs deficient years (1981-2010 rainfall); not in this data")
        mean = statistics.mean(base.values())
        rain = _yearly(code, "seasonal_rainfall", range(1997, 2023))
        deficient = {y for y, v in rain.items() if v <= 0.8 * mean}
        shares = {y: 100 * table[y].get(crop, 0.0) / sum(table[y].values())
                  for y in table if 1997 <= y <= 2022 and y in rain and sum(table[y].values()) > 0}
        d = [s for y, s in shares.items() if y in deficient]
        nrm = [s for y, s in shares.items() if y not in deficient]
        if len(d) < 2 or len(nrm) < 2:
            return _out(name, code, a, None, "pp", sorted(shares), f"too few crop years: {len(d)} deficient, {len(nrm)} normal")
        return _out(name, code, a, {"crop": crop, "deficient_share_pct": round(statistics.mean(d), 2),
                                    "normal_share_pct": round(statistics.mean(nrm), 2),
                                    "shift_pp": round(statistics.mean(d) - statistics.mean(nrm), 2),
                                    "deficient_years": sorted(y for y in shares if y in deficient)},
                    "pp", sorted(shares))

    if name == "compare_periods":
        m, old, rec = a["measure"], list(a["old"]), list(a["recent"])
        o = _yearly(code, m, range(old[0], old[1] + 1))
        r = _yearly(code, m, range(rec[0], rec[1] + 1))
        if len(o) < MIN_OLD_YEARS or len(r) < MIN_RECENT_YEARS:
            return _out(name, code, a, None, "", sorted(o) + sorted(r),
                        f"not enough years: old {len(o)}, recent {len(r)} "
                        f"(need {MIN_OLD_YEARS} old, {MIN_RECENT_YEARS} recent)")
        om, rm = statistics.mean(o.values()), statistics.mean(r.values())
        if m == "onset_day":  # rule: shift of the MEDIAN onset
            om, rm = statistics.median(o.values()), statistics.median(r.values())
            change, cu = round(rm - om, 1), "days"
        else:
            change, cu = (round(100 * (rm - om) / om, 1), "%") if om else (None, "%")
        p = mann_whitney_p(list(o.values()), list(r.values()))
        p_adj, n_corr = _corrected_p(code, m, tuple(old), tuple(rec), p)
        _, trend = mann_kendall([v for _, v in sorted({**o, **r}.items())])
        keys = ("old_median", "recent_median") if m == "onset_day" else ("old_mean", "recent_mean")
        return _out(name, code, a, {keys[0]: round(om, 1), keys[1]: round(rm, 1), "change": change,
                                    "change_units": cu, "p_value": p, "p_adj": p_adj, "trend": trend,
                                    "p_adj_note": (f"Benjamini-Hochberg across {n_corr} districts" if n_corr > 1
                                                   else "not corrected (only one district in the data)")},
                    "days" if m.endswith("_days") else ("mm" if "rain" in m else ""), [old[0], rec[1]])
    raise ValueError(f"unknown tool {name}")


def _raw_p(code, measure, old, rec):
    o = _yearly(code, measure, range(old[0], old[1] + 1))
    r = _yearly(code, measure, range(rec[0], rec[1] + 1))
    if len(o) < MIN_OLD_YEARS or len(r) < MIN_RECENT_YEARS:
        return None
    return mann_whitney_p(list(o.values()), list(r.values()))


@lru_cache(maxsize=256)
def _corrected_all(data_dir: str, measure: str, old: tuple, rec: tuple) -> dict:
    """p-values for every district in the data, corrected together (the rules use corrected p)."""
    codes = [c for c, n in code_to_name().items() if n in _rain_at(data_dir)]
    raw = {c: _raw_p(c, measure, old, rec) for c in codes}
    keep = [c for c in codes if raw[c] is not None]
    try:
        import sys
        src = str(Path(__file__).resolve().parents[1])
        if src not in sys.path:
            sys.path.insert(0, src)
        from p2.tools import correct_pvalues  # Person 2's correction (BH)
    except Exception:
        return {c: (raw[c], 1) for c in keep}
    adj = correct_pvalues([raw[c] for c in keep], "fdr_bh")
    return {c: (a, len(keep)) for c, a in zip(keep, adj)}


def _corrected_p(code, measure, old, rec, p):
    if p is None:
        return None, 0
    got = _corrected_all(str(_data_dir()), measure, old, rec).get(code)
    return got if got else (p, 1)


def _out(tool, code, args, value, units, years, note=""):
    o = {"tool": tool, "census_code_2011": code, "args": args, "value": value, "units": units,
         "years": years, "source": _CTX["source"] or SOURCE}
    if note:
        o["note"] = note
    return o
