import numpy as np

from pyrestore import plotstyle as ps


def test_apply_sets_the_shared_font_and_sizes():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ps.apply()
    assert plt.rcParams["font.sans-serif"][0] == "Arial"
    assert plt.rcParams["pdf.fonttype"] == 42                      # text stays text in the PDF
    assert min(ps.SIZE.values()) >= 7.0                            # smallest text on an A4 page


def test_apply_for_chinese_labels_changes_fonts_and_sizes_only_until_the_next_call():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pytest
    from matplotlib import font_manager

    ps.apply()
    english = dict(ps.SIZE)
    installed = {font.name for font in font_manager.fontManager.ttflist}
    if not installed & set(ps.CJK_FONTS):
        with pytest.raises(RuntimeError):
            ps.apply("zh")
    else:
        ps.apply("zh")
        assert plt.rcParams["font.family"][0] == "Arial"           # Latin letters and digits stay in Arial
        assert plt.rcParams["font.family"][1] in ps.CJK_FONTS
        assert min(ps.SIZE.values()) >= ps.MIN_SIZE_ZH
    ps.apply()                                                     # the English settings come back
    assert ps.SIZE == english
    assert plt.rcParams["font.family"] == ["sans-serif"]
    with pytest.raises(ValueError):
        ps.apply("fr")


def test_save_writes_a_png_and_a_pdf(tmp_path):
    import matplotlib

    matplotlib.use("Agg")

    fig = ps.figure(80, 40)
    fig.add_axes([0.2, 0.2, 0.7, 0.7]).plot([0, 1], [0, 1], color=ps.BLUE)
    paths = ps.save(fig, tmp_path / "figures" / "line")
    assert [p.suffix for p in paths] == [".png", ".pdf"] and all(p.stat().st_size > 0 for p in paths)
    fig = ps.figure(80, 40)
    assert [p.suffix for p in ps.save(fig, tmp_path / "figures" / "empty", svg=True)] == [".png", ".pdf", ".svg"]
    assert abs(ps.figure(80, 40).get_size_inches()[0] * 25.4 - 80) < 1e-6


def test_overlay_tints_only_the_classes_behind_the_indicators():
    id2label = {0: "road", 2: "building", 8: "vegetation", 9: "terrain", 10: "sky"}
    photo = np.full((2, 5, 3), 100, dtype=np.uint8)
    classes = np.array([[0, 2, 8, 9, 10]] * 2, dtype=np.uint8)

    plain = ps.indicator_overlay(photo, classes, id2label)
    assert plain.shape == photo.shape and plain.dtype == np.uint8
    road, building, vegetation, terrain, sky = (plain[0, k].astype(int) for k in range(5))
    assert road[0] == road[1] == road[2]                           # other classes stay grey
    assert np.array_equal(road, terrain)                           # terrain is "other" unless asked for
    assert vegetation[1] > vegetation[0] and sky[2] > sky[0] and building[0] > building[2]

    with_terrain = ps.indicator_overlay(photo, classes, id2label, terrain=True)
    assert not np.array_equal(with_terrain[0, 3], plain[0, 3])
    assert np.array_equal(with_terrain[0, 2], plain[0, 2])
