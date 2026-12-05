"""Fake tools with fixed, known answers (contract output format). No data files needed.

9001: dry plateau district; monsoon rain drops 20% after 2010, onset 9 days later recently.
9002: wet coastal district; no real change.
"""
from __future__ import annotations

import statistics

BASE = {9001: {"monsoon": 700.0, "annual": 850.0, "onset_old": 158, "onset_new": 167},
        9002: {"monsoon": 3400.0, "annual": 4000.0, "onset_old": 152, "onset_new": 153}}

CROPS = {9001: {"Ragi": (120000, 95000), "Rice": (80000, 82000), "Maize": (40000, 70000),
                "Groundnut": (60000, 25000), "Horsegram": (20000, 22000), "Cotton": (15000, 18000),
                "Jowar": (30000, 9000)},
         9002: {"Rice": (110000, 100000), "Coconut": (30000, 35000), "Arecanut": (20000, 28000),
                "Banana": (3000, 3500), "Black pepper": (1500, 1600)}}
DROUGHT_SHIFT = {"Horsegram": 2.4, "Ragi": 1.1, "Maize": -0.8, "Groundnut": -1.5, "Rice": -0.4}
DEFICIENT = {9001: [1982, 1987, 2002, 2012, 2016, 2023], 9002: [1987, 2002, 2016]}


def _doy_to_ddmm(doy: int) -> str:
    import datetime as dt
    d = dt.date(2001, 1, 1) + dt.timedelta(days=doy - 1)
    return d.strftime("%d-%m")


def _rain(code, y, kind):
    b = BASE[code][kind]
    drop = 0.8 if code == 9001 and y > 2010 else 1.0
    wiggle = ((y * 37) % 11 - 5) / 100  # deterministic +-5%
    return round(b * drop * (1 + wiggle), 1)


def _onset(code, y):
    b = BASE[code]["onset_new" if y > 2010 else "onset_old"]
    return b + ((y * 13) % 7 - 3)


def _years(a):
    return list(range(int(a["first_year"]), int(a["last_year"]) + 1))


def _period_vals(code, measure, period):
    ys = range(period[0], period[1] + 1)
    if measure in ("seasonal_rainfall", "annual_rainfall"):
        k = "monsoon" if measure == "seasonal_rainfall" else "annual"
        return [_rain(code, y, k) for y in ys]
    if measure == "onset_day":
        return [_onset(code, y) for y in ys]
    if measure == "dry_spells":
        return [2.0 + (0.6 if code == 9001 and y > 2010 else 0) for y in ys]
    if measure == "heavy_rain_days":
        return [1.2 if code == 9001 else 9.0 for y in ys]
    raise ValueError(f"unknown measure {measure}")


def _crop_area(code, crop):
    return CROPS.get(code, {}).get(crop)


def call(name: str, args: dict) -> dict:
    a = dict(args)
    code = int(a["code"])
    if code not in BASE:
        return _out(name, code, a, None, "", [], note="no data for district")
    if name in ("seasonal_rainfall", "annual_rainfall"):
        k = "monsoon" if name == "seasonal_rainfall" else "annual"
        per = {y: _rain(code, y, k) for y in _years(a)}
        return _out(name, code, a, {"mean": round(statistics.mean(per.values()), 1), "per_year": per}, "mm", list(per))
    if name == "monsoon_onset":
        per = {y: _onset(code, y) for y in _years(a)}
        med = int(statistics.median(per.values()))
        return _out(name, code, a, {"median": _doy_to_ddmm(med), "median_doy": med,
                                    "per_year": {y: _doy_to_ddmm(d) for y, d in per.items()}}, "date", list(per))
    if name == "dry_spells":
        vals = _period_vals(code, "dry_spells", (int(a["first_year"]), int(a["last_year"])))
        return _out(name, code, a, {"mean": round(statistics.mean(vals), 1)}, "spells/year", _years(a))
    if name == "heavy_rain_days":
        vals = _period_vals(code, "heavy_rain_days", (int(a["first_year"]), int(a["last_year"])))
        return _out(name, code, a, {"mean": round(statistics.mean(vals), 1)}, "days/year", _years(a))
    if name == "deficient_years":
        d = DEFICIENT[code]
        return _out(name, code, a, {"years": d, "count": len(d)}, "years", [1981, 2025])
    if name == "top_crops":
        recent = a.get("first_year", 2020) >= 2015
        rows = sorted(((c, v[1] if recent else v[0]) for c, v in CROPS[code].items()), key=lambda r: -r[1])
        rank = [{"rank": i + 1, "crop": c, "area_ha": float(ar)} for i, (c, ar) in enumerate(rows)]
        return _out(name, code, a, {"ranking": rank}, "ha", _years(a))
    if name in ("crop_area_change", "crop_trend", "drought_shift"):
        v = _crop_area(code, a["crop"])
        if v is None:
            return _out(name, code, a, None, "", [], note="crop not recorded in district")
        old, new = v
        if name == "crop_area_change":
            return _out(name, code, a, {"old_mean_ha": float(old), "recent_mean_ha": float(new),
                                        "change_pct": round(100 * (new - old) / old, 1)}, "%", [2010, 2022])
        if name == "crop_trend":
            slope = round((new - old) / 12, 1)
            return _out(name, code, a, {"sen_slope_ha_per_year": slope, "p_value": 0.01 if abs(slope) > 500 else 0.4,
                                        "trend": "decreasing" if slope < 0 else "increasing"}, "ha/year", [1997, 2022])
        return _out(name, code, a, {"shift_pp": DROUGHT_SHIFT.get(a["crop"], 0.0)}, "pp", [1997, 2022])
    if name == "compare_periods":
        m, old, rec = a["measure"], list(a["old"]), list(a["recent"])
        o, r = _period_vals(code, m, old), _period_vals(code, m, rec)
        om, rm = statistics.mean(o), statistics.mean(r)
        change = round(rm - om, 1) if m == "onset_day" else round(100 * (rm - om) / om, 1)
        big = abs(change) >= (7 if m == "onset_day" else 10)
        return _out(name, code, a, {"old_mean": round(om, 1), "recent_mean": round(rm, 1),
                                    "change": change, "change_units": "days" if m == "onset_day" else "%",
                                    "p_value": 0.001 if big else 0.42, "p_adj": 0.004 if big else 0.6,
                                    "trend": "decreasing" if change < 0 else "no trend"},
                    "mm" if "rain" in m else "", [old[0], rec[1]])
    raise ValueError(f"unknown tool {name}")


def _out(tool, code, args, value, units, years, note=""):
    o = {"tool": tool, "census_code_2011": code, "args": args, "value": value, "units": units,
         "years": years, "source": "mock"}
    if note:
        o["note"] = note
    return o
