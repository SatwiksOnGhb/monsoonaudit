"""P2 Data Retrieval and Integrity Verification Module.

Handles verifying, auditing, and retrieving required datasets:
- IMD 0.25-degree daily gridded rainfall (1981-2025)
- Ministry of Agriculture crop-wise area, production, yield statistics
- Census 2011 district boundary shapefiles
- District crosswalk and contingency plan links
"""

import csv
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("p2.retrieval")

# Default data root relative to repository
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ALT_DATA_DIR = Path(__file__).resolve().parents[2] / "Main EL (1)" / "Main EL" / "data"

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def resolve_data_dir(data_dir: Optional[Path] = None) -> Path:
    """Find the active data directory."""
    if data_dir is not None:
        return Path(data_dir)
    env = os.environ.get("P2_DATA_DIR")  # e.g. set P2_DATA_DIR to the team's Main EL/data folder
    if env:
        return Path(env)
    if DEFAULT_DATA_DIR.exists():
        return DEFAULT_DATA_DIR
    if ALT_DATA_DIR.exists():
        return ALT_DATA_DIR
    return DEFAULT_DATA_DIR


def verify_file_integrity(path: Path, expected_kind: str) -> bool:
    """Verify that a downloaded file is not corrupted or an HTML error page."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(1024)
        if expected_kind == "pdf":
            return b"%PDF" in head
        elif expected_kind == "nc":
            return head.startswith(b"CDF") or head.startswith(b"\x89HDF")
        elif expected_kind == "csv":
            return not head.lstrip().startswith(b"<")
        elif expected_kind == "dbf":
            return head[0] in (0x03, 0x83, 0x8B)  # Standard dBase versions
        elif expected_kind == "shp":
            return head.startswith(b"\x00\x00\x27\x0a")  # Big-endian 9994
        return True
    except Exception as e:
        logger.warning(f"Error checking {path}: {e}")
        return False


def verify_rainfall_files(data_dir: Optional[Path] = None,
                          start_year: int = 1981,
                          end_year: int = 2025) -> Tuple[List[int], List[int]]:
    """Check IMD rainfall NetCDF files for expected years.
    Returns (present_years, missing_or_corrupt_years).
    """
    base = resolve_data_dir(data_dir) / "imd"
    present, missing = [], []
    for y in range(start_year, end_year + 1):
        nc_file = base / f"RF25_ind{y}_rfp25.nc"
        if verify_file_integrity(nc_file, "nc"):
            present.append(y)
        else:
            missing.append(y)
    return present, missing


def verify_crop_data(data_dir: Optional[Path] = None) -> Dict[str, any]:
    """Check crop statistics CSV."""
    base = resolve_data_dir(data_dir) / "crops"
    crop_file = base / "crop-wise-area-production-yield.csv"
    alt_crop = base / "crop_apy_1997_2021.csv"

    target = crop_file if crop_file.exists() else alt_crop
    if not target.exists():
        return {"found": False, "path": None, "size_mb": 0}

    is_valid = verify_file_integrity(target, "csv")
    return {
        "found": is_valid,
        "path": str(target),
        "size_mb": round(target.stat().st_size / (1024 * 1024), 2)
    }


def verify_district_maps(data_dir: Optional[Path] = None) -> Dict[str, bool]:
    """Check Census 2011 shapefile components."""
    base = resolve_data_dir(data_dir) / "map_2011"
    status = {}
    for ext in ["shp", "shx", "dbf", "prj"]:
        f = base / f"2011_Dist.{ext}"
        kind = ext if ext in ("shp", "dbf") else None
        status[ext] = verify_file_integrity(f, kind) if kind else f.is_file()
    return status


def verify_crosswalk(data_dir: Optional[Path] = None) -> bool:
    """Check district crosswalk CSV."""
    cw = resolve_data_dir(data_dir) / "district_crosswalk.csv"
    return verify_file_integrity(cw, "csv")


def check_data_status(data_dir: Optional[Path] = None) -> Dict[str, any]:
    """Audit all data required by P2 tools and return a comprehensive status report."""
    base = resolve_data_dir(data_dir)
    rain_ok, rain_miss = verify_rainfall_files(base)
    crops_info = verify_crop_data(base)
    maps_info = verify_district_maps(base)
    cw_ok = verify_crosswalk(base)

    plans_dir = base / "plans"
    plan_count = len(list(plans_dir.glob("*/*.pdf"))) if plans_dir.exists() else 0

    return {
        "data_root": str(base),
        "rainfall_present_count": len(rain_ok),
        "rainfall_missing_count": len(rain_miss),
        "rainfall_missing_years": rain_miss,
        "crop_data": crops_info,
        "maps_status": maps_info,
        "maps_complete": all(maps_info.values()),
        "crosswalk_present": cw_ok,
        "plan_pdf_count": plan_count,
        "ready_for_pipeline": len(rain_ok) >= 30 and crops_info["found"] and all(maps_info.values())
    }


def download_file(url: str, dest_path: Path, kind: str, form: Optional[dict] = None) -> bool:
    """Download a file with atomic rename and content check."""
    if dest_path.exists() and verify_file_integrity(dest_path, kind):
        return True

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    method = "POST" if form else "GET"

    try:
        with requests.request(method, url, data=form, headers=HEADERS, timeout=60, stream=True) as r:
            r.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)

        if not verify_file_integrity(tmp_path, kind):
            if tmp_path.exists():
                tmp_path.unlink()
            raise ValueError(f"Downloaded content failed integrity check ({kind})")

        tmp_path.replace(dest_path)
        logger.info(f"Successfully retrieved {dest_path.name}")
        return True
    except Exception as e:
        logger.error(f"Download failed for {url}: {e}")
        if tmp_path.exists():
            tmp_path.unlink()
        return False


def fetch_rainfall_year(year: int, dest_dir: Path) -> bool:
    """Download single IMD rainfall year."""
    url = "https://imdpune.gov.in/cmpg/Griddata/RF25.php"
    out_file = dest_dir / f"RF25_ind{year}_rfp25.nc"
    return download_file(url, out_file, kind="nc", form={"RF25": str(year)})


if __name__ == "__main__":
    report = check_data_status()
    print("--- P2 Data Retrieval Status ---")
    for k, v in report.items():
        print(f"{k}: {v}")
