"""Draw an approximate outline for Bengaluru Urban and save it for the dashboard map.

Why: Person 1's boundary file has no shape for Bengaluru Urban (and ICAR-CRIDA published no plan for it), so the
map showed an empty gap in the middle of the Bengaluru Rural / Ramanagara / Kolar ring.

How: the outline is that gap. The neighbouring districts are joined up (a "closing" with a 0.25 degree brush), the
neighbours are cut away, and the piece that holds the city centre is kept, smoothed a little and simplified.
The result is about 0.16 square degrees against about 0.18 for the real district, but it is NOT an official
boundary. The dashboard says so under the map.

Run once from the repo root (needs shapely, which the dashboard itself does not):
    pip install shapely
    python scripts/make_bengaluru_urban_outline.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "p1" / "districts.csv"
OUT = ROOT / "dashboard" / "assets" / "bengaluru_urban_outline.geojson"
NEIGHBOURS = ["Bengaluru_Rural", "Ramanagara", "Kolar", "Chikkaballapur", "Tumakuru", "Mandya", "Mysore", "Chamarajanagar"]
CITY = Point(77.59, 12.97)   # Bengaluru city centre (lon, lat)
CLOSE, OPEN, SIMPLIFY = 0.25, 0.02, 0.002


def main() -> None:
    d = pd.read_csv(SRC)
    shapes = {r.district_name: shape(json.loads(r.geometry)) for r in d.itertuples()}
    missing = [n for n in NEIGHBOURS if n not in shapes]
    if missing:
        raise SystemExit(f"districts missing from {SRC}: {missing}")
    ring = unary_union([shapes[n] for n in NEIGHBOURS])
    closed = ring.buffer(CLOSE, resolution=32).buffer(-CLOSE, resolution=32)
    gap = closed.difference(ring).intersection(box(77.2, 12.6, 78.0, 13.4))
    parts = list(gap.geoms) if gap.geom_type == "MultiPolygon" else [gap]
    piece = next((p for p in parts if p.contains(CITY)), None)
    if piece is None:
        raise SystemExit("the gap does not contain the city centre; check the neighbour list")
    smooth = piece.buffer(-OPEN, resolution=16).buffer(OPEN, resolution=16)
    if smooth.is_empty or not smooth.contains(CITY):
        smooth = piece
    if smooth.geom_type == "MultiPolygon":
        smooth = max(smooth.geoms, key=lambda p: p.area)
    out = smooth.simplify(SIMPLIFY)
    feat = {"type": "Feature", "geometry": json.loads(json.dumps(mapping(out), default=list)),
            "properties": {"name": "Bengaluru Urban", "census_code_2011": 572, "approximate": True,
                           "note": "No ICAR-CRIDA plan. Outline drawn as the gap between neighbouring districts; not an official boundary."}}

    def rnd(c):
        return [round(c[0], 4), round(c[1], 4)] if isinstance(c[0], (int, float)) else [rnd(x) for x in c]
    feat["geometry"]["coordinates"] = rnd(feat["geometry"]["coordinates"])
    OUT.write_text(json.dumps({"type": "FeatureCollection", "features": [feat]}, separators=(",", ":")), encoding="utf-8")
    b = out.bounds
    print(f"wrote {OUT.relative_to(ROOT)}: area {out.area:.3f} sq deg, bounds lon {b[0]:.2f}-{b[2]:.2f}, lat {b[1]:.2f}-{b[3]:.2f}")


if __name__ == "__main__":
    main()
