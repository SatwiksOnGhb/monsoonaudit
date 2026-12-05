"""P2 Data Preprocessing Module.

Cleans and harmonizes crop statistics and gridded daily rainfall data:
- Missing value, duplicate, and data type handling
- District crosswalk harmonization (Census 2011 codes, split/renamed districts)
- Standardized crop name mapping
- District-level spatial rainfall aggregation and onset computation
"""

import csv
import logging
import struct
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio

from .crop_mapping import map_crop_name
from .data_retrieval import resolve_data_dir

logger = logging.getLogger("p2.preprocessing")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ---------------------------------------------------------
# 1. CROP DATA PREPROCESSING
# ---------------------------------------------------------

def preprocess_crops(crops_csv_path: Optional[Path] = None,
                     crosswalk_csv_path: Optional[Path] = None,
                     out_path: Optional[Path] = None) -> pd.DataFrame:
    """Clean, deduplicate, harmonize, and standardize the crop statistics dataset."""
    base = resolve_data_dir()
    crops_path = Path(crops_csv_path) if crops_csv_path else base / "crops" / "crop-wise-area-production-yield.csv"
    cw_path = Path(crosswalk_csv_path) if crosswalk_csv_path else base / "district_crosswalk.csv"

    if not crops_path.exists():
        raise FileNotFoundError(f"Crop dataset not found at {crops_path}")
    if not cw_path.exists():
        raise FileNotFoundError(f"District crosswalk not found at {cw_path}")

    logger.info(f"Loading raw crop dataset from {crops_path}...")
    df = pd.read_csv(crops_path, low_memory=False)
    initial_rows = len(df)
    logger.info(f"Loaded {initial_rows} raw records.")

    # 1. Clean column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # 2. Drop duplicates
    df = df.drop_duplicates()
    dedup_rows = len(df)
    if initial_rows - dedup_rows > 0:
        logger.info(f"Removed {initial_rows - dedup_rows} duplicate records.")

    # 3. Parse years: "1997-1998" -> start year 1997 (int)
    def parse_year(val):
        if pd.isna(val):
            return None
        s = str(val).split("-")[0].strip()
        return int(s) if s.isdigit() else None

    df["start_year"] = df["year"].apply(parse_year)
    df = df.dropna(subset=["start_year"])
    df["start_year"] = df["start_year"].astype(int)

    # 4. Clean numerical metrics
    for col in ["area", "production", "yield"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            # Negative values are physical impossibilities -> set to NaN
            df.loc[df[col] < 0, col] = np.nan

    # 5. Filter out state total summaries
    if "district_name" in df.columns:
        df = df[~df["district_name"].astype(str).str.contains("Total|State Total", case=False, na=False)]

    # 6. Load crosswalk
    logger.info(f"Applying district crosswalk from {cw_path}...")
    cw = pd.read_csv(cw_path)
    cw.columns = [c.strip().lower().replace(" ", "_") for c in cw.columns]

    # Normalize district names for joining
    df["join_dist"] = df["district_name"].astype(str).str.strip().str.lower()
    df["join_state"] = df["state_name"].astype(str).str.strip().str.lower()

    cw["join_dist"] = cw["crop_district"].astype(str).str.strip().str.lower()
    cw["join_state"] = cw["state"].astype(str).str.strip().str.lower()

    # In crosswalk, Telangana districts were historically Andhra Pradesh
    cw_subset = cw[["join_state", "join_dist", "map_district_2011", "census_code_2011", "plan_district"]].drop_duplicates()

    # Join
    merged = df.merge(cw_subset, on=["join_state", "join_dist"], how="left")

    # For Telangana districts recorded under Andhra Pradesh in older records:
    ap_mask = merged["census_code_2011"].isna() & (merged["join_state"] == "andhra pradesh")
    if ap_mask.any():
        cw_tg = cw[cw["state"] == "Telangana"][["join_dist", "map_district_2011", "census_code_2011", "plan_district"]].drop_duplicates()
        merged_ap = merged[ap_mask].drop(columns=["map_district_2011", "census_code_2011", "plan_district"]).merge(
            cw_tg, on="join_dist", how="left"
        )
        merged.loc[ap_mask, ["map_district_2011", "census_code_2011", "plan_district"]] = merged_ap[
            ["map_district_2011", "census_code_2011", "plan_district"]
        ].values

    unmapped = merged["census_code_2011"].isna().sum()
    if unmapped > 0:
        logger.warning(f"{unmapped} records could not be mapped to Census 2011 code (outside focus states or unlisted).")

    # 7. Map crop names to standardized official names
    logger.info("Standardizing crop names...")
    crop_cache = {}

    def get_std_crop(raw_name):
        if pd.isna(raw_name):
            return None, "empty"
        if raw_name not in crop_cache:
            std, mtype, _ = map_crop_name(str(raw_name))
            crop_cache[raw_name] = (std, mtype)
        return crop_cache[raw_name]

    std_tuples = [get_std_crop(c) for c in merged["crop_name"]]
    merged["standard_crop_name"] = [t[0] for t in std_tuples]
    merged["crop_match_type"] = [t[1] for t in std_tuples]

    # Keep only records mapped to Census 2011 code
    clean_df = merged[merged["census_code_2011"].notna()].copy()
    clean_df["census_code_2011"] = clean_df["census_code_2011"].astype(int)

    # Reorder clean columns
    cols_order = [
        "census_code_2011", "map_district_2011", "plan_district", "state_name", "start_year",
        "standard_crop_name", "crop_name", "crop_type", "season", "area", "production", "yield",
        "crop_match_type"
    ]
    cols_to_keep = [c for c in cols_order if c in clean_df.columns]
    clean_df = clean_df[cols_to_keep]

    # Save output if path given or default
    save_path = Path(out_path) if out_path else base / "processed" / "clean_crops.csv"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(save_path, index=False)
    logger.info(f"Preprocessed crop statistics saved to {save_path} ({len(clean_df)} records).")

    return clean_df


# ---------------------------------------------------------
# 2. RAINFALL AND BOUNDARY PREPROCESSING
# ---------------------------------------------------------

def load_census_district_shapes(dbf_path: Path, shp_path: Path) -> Dict[int, Dict[str, any]]:
    """Parse Census 2011 shapefile and return bounding box and records for each census code."""
    # Read DBF records
    rec_info = []
    with open(dbf_path, "rb") as f:
        hdr = f.read(32)
        num_recs, hdr_len, rec_len = struct.unpack("<IHH", hdr[4:12])
        f.seek(hdr_len)
        for i in range(num_recs):
            raw = f.read(rec_len)
            code_str = raw[-10:].decode("ascii", errors="ignore").strip()
            dist_str = raw[1:51].decode("ascii", errors="ignore").strip()
            state_str = raw[51:101].decode("ascii", errors="ignore").strip()
            code = int(code_str) if code_str.isdigit() else -1
            rec_info.append({"index": i, "census_code": code, "district": dist_str, "state": state_str})

    # Read SHP boxes
    dist_map = {}
    with open(shp_path, "rb") as f:
        f.seek(100)
        for i, info in enumerate(rec_info):
            hdr = f.read(8)
            if not hdr:
                break
            num, rlen = struct.unpack(">2i", hdr)
            stype = struct.unpack("<i", f.read(4))[0]
            box = struct.unpack("<4d", f.read(32))  # (xmin, ymin, xmax, ymax)
            f.seek(rlen * 2 - 36, 1)  # Skip rest of polygon data

            code = info["census_code"]
            if code > 0:
                dist_map[code] = {
                    "census_code": code,
                    "district": info["district"],
                    "state": info["state"],
                    "box": box  # (lon_min, lat_min, lon_max, lat_max)
                }

    return dist_map


IMD_LONS = np.arange(66.5, 100.25, 0.25)
IMD_LATS = np.arange(6.5, 38.75, 0.25)


def load_census_district_polygons(dbf_path: Path, shp_path: Path,
                                  census_codes: Optional[List[int]] = None) -> Dict[int, Dict[str, any]]:
    """Like load_census_district_shapes, but also reads each district's polygon rings (lon, lat).
    Pure Python shapefile reader (polygon type 5), so no geopandas needed."""
    shapes = load_census_district_shapes(dbf_path, shp_path)
    order = []
    with open(dbf_path, "rb") as f:
        hdr = f.read(32)
        num_recs, hdr_len, rec_len = struct.unpack("<IHH", hdr[4:12])
        f.seek(hdr_len)
        for _ in range(num_recs):
            raw = f.read(rec_len)
            code_str = raw[-10:].decode("ascii", errors="ignore").strip()
            order.append(int(code_str) if code_str.isdigit() else -1)
    want = set(census_codes) if census_codes else None
    with open(shp_path, "rb") as f:
        f.seek(100)
        for code in order:
            hdr = f.read(8)
            if not hdr:
                break
            _, rlen = struct.unpack(">2i", hdr)
            body = f.read(rlen * 2)
            if code <= 0 or (want is not None and code not in want) or code not in shapes:
                continue
            stype = struct.unpack("<i", body[:4])[0]
            if stype not in (5, 15, 25):
                continue
            n_parts, n_points = struct.unpack("<2i", body[36:44])
            parts = list(struct.unpack(f"<{n_parts}i", body[44:44 + 4 * n_parts]))
            pts = np.frombuffer(body[44 + 4 * n_parts:44 + 4 * n_parts + 16 * n_points], dtype="<f8").reshape(-1, 2)
            parts.append(n_points)
            shapes[code]["rings"] = [pts[parts[i]:parts[i + 1]] for i in range(n_parts)]
    return shapes


def _inside(px: np.ndarray, py: np.ndarray, rings) -> np.ndarray:
    """Even-odd ray casting over all rings (handles holes and multi-part districts)."""
    inside = np.zeros(px.shape, dtype=bool)
    for ring in rings:
        x, y = ring[:, 0], ring[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        for xa, ya, xb, yb in zip(x, y, x2, y2):
            cross = (ya > py) != (yb > py)
            if not cross.any():
                continue
            xint = xa + (py - ya) * (xb - xa) / ((yb - ya) if yb != ya else 1e-12)
            inside ^= cross & (px < xint)
    return inside


def district_grid_cells(info: Dict[str, any]) -> Dict[str, any]:
    """IMD 0.25 deg grid cells whose centre lies inside the district polygon.
    Falls back to the old bounding-box (+0.25 deg) selection if no centre is inside (tiny districts)
    or the polygon could not be read."""
    box = info["box"]
    li = np.where((IMD_LONS >= box[0] - 0.25) & (IMD_LONS <= box[2] + 0.25))[0]
    la = np.where((IMD_LATS >= box[1] - 0.25) & (IMD_LATS <= box[3] + 0.25))[0]
    if len(li) == 0:
        li = np.array([np.argmin(np.abs(IMD_LONS - (box[0] + box[2]) / 2))])
    if len(la) == 0:
        la = np.array([np.argmin(np.abs(IMD_LATS - (box[1] + box[3]) / 2))])
    lat_slice = slice(la.min(), la.max() + 1)
    lon_slice = slice(li.min(), li.max() + 1)
    gx, gy = np.meshgrid(IMD_LONS[lon_slice], IMD_LATS[lat_slice])
    mask = _inside(gx, gy, info["rings"]) if info.get("rings") else np.zeros(gx.shape, dtype=bool)
    method = "polygon"
    if not mask.any():
        mask = np.ones(gx.shape, dtype=bool)
        method = "bounding_box"
    return {"lat_slice": lat_slice, "lon_slice": lon_slice, "mask": mask, "n_cells": int(mask.sum()),
            "method": method}


def district_daily_series(rain_var, cells: Dict[str, any]) -> np.ndarray:
    """Area-mean daily rain (mm) over the district's grid cells. -999 / sea cells are ignored."""
    sub = np.array(rain_var[:, cells["lat_slice"], cells["lon_slice"]], dtype=float)
    sub[sub < 0] = np.nan
    sub[:, ~cells["mask"]] = np.nan
    with np.errstate(invalid="ignore"):
        daily = np.nanmean(sub, axis=(1, 2))
    return daily


def _doy_index(year: int, month: int, day: int) -> int:
    import datetime as _dt
    return (_dt.date(year, month, day) - _dt.date(year, 1, 1)).days


def compute_onset_date(daily_series: np.ndarray, year: int, no_dry_spell: bool = False) -> Optional[int]:
    """Compute the monsoon onset day for a given year using project definition (decision rules v2):
    first day from 1 June with 20 mm or more over 3 consecutive days (monsoon arrival, as plans state it).
    no_dry_spell=True adds the old v1 test: not followed by a dry spell of 7+ days (< 2.5 mm) within 30 days.
    
    Returns day of year (1-based, e.g. 153 for June 2 in non-leap year), or None if no onset.
    """
    is_leap = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
    # Day index of June 1 (0-based)
    june_1_idx = 152 if is_leap else 151
    total_days = len(daily_series)

    # Search window from June 1 to the end of the SW monsoon (30 September)
    search_end = min(total_days - 33, june_1_idx + 122)

    for i in range(june_1_idx, search_end):
        # Condition 1: 20 mm or more over 3 consecutive days
        three_day_sum = np.sum(daily_series[i:i + 3])
        if three_day_sum >= 20.0:
            if not no_dry_spell:
                return i + 1
            # Condition 2: Not followed by a dry spell of 7+ days within the next 30 days
            # Post onset 30-day window: i+3 to i+33
            window = daily_series[i + 3: i + 33]
            dry_days = (window < 2.5).astype(int)

            # Check consecutive dry days
            max_dry_run = 0
            curr_dry_run = 0
            for d in dry_days:
                if d == 1:
                    curr_dry_run += 1
                    if curr_dry_run > max_dry_run:
                        max_dry_run = curr_dry_run
                else:
                    curr_dry_run = 0

            if max_dry_run < 7:
                # Valid onset found! Return 1-based day of year
                return i + 1

    return None


def preprocess_district_rainfall(census_codes: Optional[List[int]] = None,
                                 data_dir: Optional[Path] = None,
                                 years: range = range(1981, 2026),
                                 out_path: Optional[Path] = None) -> pd.DataFrame:
    """Preprocess IMD rainfall data into district-level annual seasonal metrics and onset dates."""
    base = resolve_data_dir(data_dir)
    shp_file = base / "map_2011" / "2011_Dist.shp"
    dbf_file = base / "map_2011" / "2011_Dist.dbf"
    imd_dir = base / "imd"

    if not shp_file.exists() or not dbf_file.exists():
        raise FileNotFoundError("Shapefile or DBF not found in map_2011.")

    logger.info("Loading district boundaries (polygons)...")
    dist_shapes = load_census_district_polygons(dbf_file, shp_file, census_codes)

    target_codes = census_codes if census_codes else sorted(dist_shapes.keys())
    district_grid_info = {}
    for code in target_codes:
        if code not in dist_shapes:
            continue
        district_grid_info[code] = {**district_grid_cells(dist_shapes[code]),
                                    "district": dist_shapes[code]["district"],
                                    "state": dist_shapes[code]["state"]}
        if district_grid_info[code]["method"] != "polygon":
            logger.warning(f"District {code}: no grid centre inside polygon, using bounding box.")

    records = []
    logger.info(f"Extracting rainfall time series for {len(district_grid_info)} districts across {len(years)} years...")

    for y in years:
        nc_file = imd_dir / f"RF25_ind{y}_rfp25.nc"
        if not nc_file.exists():
            continue

        try:
            f = sio.netcdf_file(nc_file, "r", mmap=False)
            rain_var = f.variables["RAINFALL"]
            jun1, oct1 = _doy_index(y, 6, 1), _doy_index(y, 10, 1)
            mar1 = _doy_index(y, 3, 1)
            seasons = {"jjas": (jun1, oct1), "ond": (oct1, None), "mam": (mar1, jun1), "jf": (0, mar1), "annual": (0, None)}

            for code, dinfo in district_grid_info.items():
                daily_series = district_daily_series(rain_var, dinfo)
                daily_series = np.nan_to_num(daily_series, nan=0.0)
                jjas = daily_series[jun1:oct1]  # 1 June - 30 September

                records.append({
                    "census_code_2011": code,
                    "district": dinfo["district"],
                    "state": dinfo["state"],
                    "year": y,
                    "grid_cells": dinfo["n_cells"],
                    "jjas_rainfall_mm": round(float(np.sum(jjas)), 1),
                    "annual_rainfall_mm": round(float(np.sum(daily_series)), 1),
                    "ond_rainfall_mm": round(float(np.sum(daily_series[oct1:])), 1),   # NE monsoon Oct-Dec
                    "mam_rainfall_mm": round(float(np.sum(daily_series[mar1:jun1])), 1),  # summer Mar-May
                    "jf_rainfall_mm": round(float(np.sum(daily_series[:mar1])), 1),  # winter Jan-Feb
                    **{f"{s}_rainy_days": int(np.sum(daily_series[a:b] >= 2.5)) for s, (a, b) in seasons.items()},
                    "jjas_dry_days": int(np.sum(jjas < 2.5)),
                    "jjas_heavy_rain_days": int(np.sum(jjas >= 64.5)),
                    "onset_doy": compute_onset_date(daily_series, y)
                })

            del rain_var
            f.close()
        except Exception as e:
            logger.error(f"Error processing year {y}: {e}")

    rain_df = pd.DataFrame(records)
    save_path = Path(out_path) if out_path else base / "processed" / "district_rainfall_annual.csv"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    rain_df.to_csv(save_path, index=False)
    logger.info(f"Annual district rainfall metrics saved to {save_path} ({len(rain_df)} rows).")

    return rain_df
