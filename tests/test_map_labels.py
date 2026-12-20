import geopandas as gpd
from shapely.geometry import Point

from pyrestore.map import make_map


def test_high_candidate_map_has_correct_label(tmp_path):
    data = gpd.GeoDataFrame(
        {"score": [0.9], "candidate_high_cluster": [True]},
        geometry=[Point(114, 22.6)], crs=4326,
    )
    target = tmp_path / "map.html"
    make_map(data, "score", str(target), candidate_col="candidate_high_cluster")
    html = target.read_text()
    assert "Candidate high-score cluster" in html
    assert "significant High-High" in html
    assert "Candidate low-score" not in html


def test_popup_shows_capture_score_and_lisa_result(tmp_path):
    data = gpd.GeoDataFrame(
        {
            "capture_id": ["sz-001"],
            "score": [0.4567],
            "lisa_q": [3],
            "lisa_label": ["Not significant"],
            "lisa_p_adj": [0.2325],
            "candidate_low_cluster": [False],
        },
        geometry=[Point(114, 22.6)], crs=4326,
    )
    target = tmp_path / "map.html"
    make_map(data, "score", str(target))
    html = target.read_text()
    assert "<b>sz-001</b>" in html
    assert "score = 0.46" in html
    assert "LISA quadrant: Low-Low" in html
    assert "FDR-adjusted p = 0.233" in html
    assert "Screening result: Not significant" in html
