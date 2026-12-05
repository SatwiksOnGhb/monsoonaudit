"""The approximate Bengaluru Urban outline drawn on the overview map (dashboard/assets/bengaluru_urban_outline.geojson)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT))

FILE = ROOT / "dashboard" / "assets" / "bengaluru_urban_outline.geojson"


def inside(point, ring):
    """Ray casting: is (lon, lat) inside the ring."""
    x, y = point
    hit = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def test_outline_file_is_one_polygon_around_the_city():
    data = json.loads(FILE.read_text(encoding="utf-8"))
    assert len(data["features"]) == 1
    ft = data["features"][0]
    assert ft["properties"]["approximate"] is True
    assert ft["geometry"]["type"] == "Polygon"
    ring = [tuple(c) for c in ft["geometry"]["coordinates"][0]]
    assert len(ring) > 10
    assert all(77.0 < lon < 78.2 and 12.4 < lat < 13.5 for lon, lat in ring)
    assert inside((77.59, 12.97), ring)          # Bengaluru city centre
    assert not inside((78.4, 13.0), ring)        # a point far east


def test_overview_adds_it_as_a_no_plan_feature_that_cannot_be_selected():
    import pytest
    pytest.importorskip("folium")
    pytest.importorskip("streamlit")
    pytest.importorskip("streamlit_folium")
    from screens import overview
    feats = overview._no_plan_features()
    assert len(feats) == 1
    p = feats[0]["properties"]
    assert p["code"] is None and p["no_plan"] is True and p["in_run"] is False
    for key in ("name", "t_metric", "t_fresh", "t_conf", "t_claims", "t_verd"):
        assert key in p
