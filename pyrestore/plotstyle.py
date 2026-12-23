"""One plotting style for every figure of the project: report, slides and notebooks.

Colours are the Okabe-Ito set, which stays distinguishable with the common forms of colour
blindness; continuous values use viridis. Sizes are chosen for an A4 page with a 170 mm text
width: figures are drawn at their printed size and placed at 100%, so the smallest text is 7 pt
on paper. Text inside a figure is kept to short labels; explanations belong in the caption.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]
# Chinese figures: Latin letters and digits stay in Arial, Chinese characters fall back to the
# first of these fonts that is installed. Hiragino Sans GB has a regular and a bold weight.
CJK_FONTS = ["Hiragino Sans GB", "PingFang SC", "Heiti SC", "Noto Sans CJK SC", "Source Han Sans SC",
             "Microsoft YaHei", "SimHei", "Arial Unicode MS"]
MIN_SIZE_ZH = 7.5   # smallest text of a Chinese figure, in points
TEXT_WIDTH_MM = 170.0

INK = "#1a1a1a"
GREY = "#5f5f5f"
RULE = "#4a4a4a"
LIGHT = "#b0b0b0"

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"

BLUE_FILL = "#E1EEF7"
VERMILLION_FILL = "#FBE8DC"
GREEN_FILL = "#DFF2EC"
GREY_FILL = "#F1F1F1"

SEQUENTIAL = "viridis"
# Five viridis stops, for places that need plain hex colours (the folium maps).
SEQUENTIAL_STOPS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]

# Colours of the segmentation overlay: only the classes behind the three indicators are coloured.
OVERLAY = {"vegetation": GREEN, "sky": SKY, "enclosure": ORANGE, "terrain": "#F0E442"}
ENCLOSURE_CLASSES = ("building", "wall", "fence")

SIZE = {"title": 8.5, "label": 8.0, "tick": 7.5, "note": 7.0}
_SIZE_EN = dict(SIZE)
LINE = {"axis": 0.5, "box": 0.8, "data": 1.2}
PNG_DPI = 600


def apply(lang: str = "en") -> None:
    """Set the matplotlib defaults shared by all figures.

    ``lang="zh"`` is for figures with Chinese labels: the font list gets the installed Chinese
    fonts as fallbacks, and no text size stays below ``MIN_SIZE_ZH``. Everything else is the same,
    so the two language versions of a figure differ only in their labels.
    """
    import matplotlib.pyplot as plt

    if lang not in ("en", "zh"):
        raise ValueError("lang must be 'en' or 'zh'")
    SIZE.update(_SIZE_EN)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
            "font.size": SIZE["tick"],
            "axes.titlesize": SIZE["title"],
            "axes.titleweight": "bold",
            "axes.labelsize": SIZE["label"],
            "xtick.labelsize": SIZE["tick"],
            "ytick.labelsize": SIZE["tick"],
            "legend.fontsize": SIZE["tick"],
            "axes.linewidth": LINE["axis"],
            "xtick.major.width": LINE["axis"],
            "ytick.major.width": LINE["axis"],
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": PNG_DPI,
        }
    )
    if lang == "zh":
        import logging

        from matplotlib import font_manager

        # the fallback fonts have no exact "bold" weight, and their PDF subsets drop an unused key: both are reported
        # for every text, so the two loggers are limited to errors
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
        logging.getLogger("fontTools").setLevel(logging.ERROR)

        installed = {font.name for font in font_manager.fontManager.ttflist}
        chinese = [name for name in CJK_FONTS if name in installed]
        if not chinese:
            raise RuntimeError("no Chinese font found; install one of: " + ", ".join(CJK_FONTS))
        # matplotlib falls back from one font to the next only when the families are named here
        plt.rcParams["font.family"] = [FONT_FAMILY[0], *chinese]
        plt.rcParams["axes.unicode_minus"] = False
        for key, value in SIZE.items():
            SIZE[key] = max(value, MIN_SIZE_ZH)
        plt.rcParams.update({"font.size": SIZE["tick"], "xtick.labelsize": SIZE["tick"],
                             "ytick.labelsize": SIZE["tick"], "legend.fontsize": SIZE["tick"]})


def figure(width_mm: float, height_mm: float, **kwargs: Any):
    """A matplotlib figure sized in millimetres."""
    import matplotlib.pyplot as plt

    return plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), **kwargs)


def save(fig: Any, stem: str | Path, *, close: bool = True, svg: bool = False) -> list[Path]:
    """Save a figure as a 600 dpi PNG and a vector PDF with embedded fonts; ``svg=True`` adds an SVG."""
    import matplotlib.pyplot as plt

    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    fig.savefig(paths[0], dpi=PNG_DPI)
    fig.savefig(paths[1])
    if svg:
        paths.append(stem.with_suffix(".svg"))
        fig.savefig(paths[2])
    if close:
        plt.close(fig)
    return paths


def indicator_overlay(photo: Any, classes: Any, id2label: dict[int, str], *, terrain: bool = False) -> Any:
    """Tint a photo with the classes behind the indicators; every other class is shown pale.

    ``photo`` is an RGB array, ``classes`` the per-pixel class index from
    ``pyrestore.cv.segment_map``. Vegetation (GVI), sky (SVF) and building, wall and fence
    (enclosure) get one colour each; ``terrain=True`` also tints terrain, the class that holds
    grass. Returns an RGB uint8 array of the same size.
    """
    import numpy as np
    from matplotlib.colors import to_rgb

    photo = np.asarray(photo, dtype=float)
    grey = photo.mean(axis=2, keepdims=True)
    out = 0.35 * photo + 0.65 * (0.55 * grey + 0.45 * 255.0)   # pale version of the photo
    names = {name: cid for cid, name in id2label.items()}
    groups = {"vegetation": ["vegetation"], "sky": ["sky"], "enclosure": list(ENCLOSURE_CLASSES)}
    if terrain:
        groups["terrain"] = ["terrain"]
    for key, members in groups.items():
        mask = np.isin(classes, [names[m] for m in members if m in names])
        colour = np.array(to_rgb(OVERLAY[key])) * 255.0
        out[mask] = 0.4 * photo[mask] + 0.6 * colour
    return out.clip(0, 255).astype("uint8")
