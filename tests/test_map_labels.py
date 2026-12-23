import geopandas as gpd
from shapely.geometry import Point

from pyrestore.map import make_map, photo_map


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


def test_photo_map_puts_the_photo_score_and_credit_in_the_popup(tmp_path):
    import pandas as pd
    from PIL import Image

    from pyrestore.map import photo_map

    (tmp_path / "images").mkdir()
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (64, 48), (90, 140, 70)).save(tmp_path / "images" / name)
    table = pd.DataFrame({"capture_id": ["a", "b"], "image_path": ["images/a.jpg", "images/b.jpg"],
                          "lon": [9.20, 9.21], "lat": [45.47, 45.48], "score": [0.25, 0.75], "GVI": [0.1, 0.4],
                          "url": ["https://example.org/a", "https://example.org/b"]})
    out = photo_map(table, "score", tmp_path / "map.html", image_dir=str(tmp_path), rows=[("GVI", "GVI")],
                    credit="(c) Someone, CC BY-SA 4.0", link_col="url", legend_title="Mean score")
    text = (tmp_path / "map.html").read_text(encoding="utf-8")
    assert out.endswith("map.html")
    assert text.count("data:image/jpeg;base64,") == 2
    assert "CC BY-SA 4.0" in text and "https://example.org/a" in text and "Mean score" in text


def _two_photo_table(tmp_path):
    import pandas as pd
    from PIL import Image

    (tmp_path / "images").mkdir()
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (64, 48), (90, 140, 70)).save(tmp_path / "images" / name)
    return pd.DataFrame({"capture_id": ["a", "b"], "image_path": ["images/a.jpg", "images/b.jpg"],
                         "lon": [9.20, 9.21], "lat": [45.47, 45.48], "score": [0.35, 0.55]})


def test_photo_map_prints_a_narrowed_colour_range_and_has_scale_and_north_arrow(tmp_path):
    from pyrestore.map import photo_map

    table = _two_photo_table(tmp_path)
    photo_map(table, "score", tmp_path / "map.html", image_dir=str(tmp_path), vmin=0.3, vmax=0.6, open_popup="b")
    text = (tmp_path / "map.html").read_text(encoding="utf-8")
    assert "Colour range 0.30 to 0.60" in text and "0 to 1 scale" in text
    assert "imperial: false" in text and "<b>N</b>" in text        # metric scale bar, north arrow
    assert "#440154" in text and "#fde725" in text                  # viridis, not red-green
    assert text.count("openPopup") == 1                             # only the requested pop-up is open

    photo_map(table, "score", tmp_path / "full.html", image_dir=str(tmp_path))
    assert "Colour range" not in (tmp_path / "full.html").read_text(encoding="utf-8")


def test_photo_map_rejects_an_empty_colour_range(tmp_path):
    import pytest

    from pyrestore.map import photo_map

    with pytest.raises(ValueError, match="vmax must be larger"):
        photo_map(_two_photo_table(tmp_path), "score", tmp_path / "map.html", image_dir=str(tmp_path),
                  vmin=0.5, vmax=0.5)


def test_maps_take_their_tiles_from_another_server_when_opened_as_a_local_file(tmp_path):
    """tile.openstreetmap.org refuses requests without a referrer, which is what a page opened from disk sends."""
    data = gpd.GeoDataFrame({"capture_id": ["sz-001"], "score": [0.4], "human": [0.5]}, geometry=[Point(114, 22.6)],
                            crs=4326)
    make_map(data, "score", str(tmp_path / "points.html"), legend_title="Mean VLM score",
             rows=[("Mean human rating", "human")], note_html="Photos are not shown.")
    photo_map(_two_photo_table(tmp_path), "score", tmp_path / "photos.html", image_dir=str(tmp_path))
    for name in ("points.html", "photos.html"):
        html = (tmp_path / name).read_text()
        assert "'https://tile.openstreetmap.' + (location.protocol === 'file:' ? 'de' : 'org') + '/{z}/{x}/{y}.png'" \
            in html
        assert "OpenStreetMap</a> contributors" in html
    points = (tmp_path / "points.html").read_text()
    assert "Mean VLM score = 0.40" in points and "Mean human rating = 0.50" in points
    assert "Photos are not shown." in points
