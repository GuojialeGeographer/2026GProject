"""Draw the framework figure of the report: the six steps of the tool on one page.

    uv run python scripts/make_framework_figure.py              # English, docs/figures/fig_framework
    uv run python scripts/make_framework_figure.py --lang zh    # Chinese, report/zh/figures/fig_framework_zh

Panels 01 to 04 follow one example photo through the tool, panels 05 and 06 are the two cases. Every
number is read from the repository: the indicators and scores of the example photo from data/example/,
the three R2 values from docs/results/table8_model_comparison.csv, the Milan points and scores from
docs/results/milan_indicators.csv, the Shenzhen positions from data/shenzhen/manifest.csv; the five
blocks come from pyrestore.benchmark.longitude_blocks. Nothing in the repository is changed except the
figure itself. Sizes are in millimetres with the origin at the top left; the figure is 170 x 190 mm.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_lang import add_arguments, target
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from PIL import Image

from pyrestore import plotstyle as ps
from pyrestore import run_task
from pyrestore.benchmark import longitude_blocks

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
add_arguments(parser)
ARGS = parser.parse_args()
ROOT, LANG = Path(__file__).resolve().parents[1], ARGS.lang

# ----------------------------------------------------------------------------------- labels in both languages
TEXT = {
    "zh": {
        "t01": "输入数据", "t02": "视觉指标", "t03": "视觉语言模型（VLM）评分", "t04": "合并数据表",
        "t05": "与人工评分的检验", "t06": "空间分析与制图", "tag05": "深圳 {sz} 张", "tag06": "米兰 {mi} 张",
        "photo": "街景照片", "photo_l": ["示例取自米兰", "Città Studi，", "02 至 04", "以这张为例"],
        "where": "照片坐标", "where_l": ["清单里每张照片", "一行；图为米兰", "案例的 {mi} 个位置"],
        "human": "人工评分（可选）", "human_l": ["深圳 {sz} 个点，", "PRS-11 四个", "维度，0 到 1"],
        "seg": "语义分割（SegFormer-B0）",
        "gvi": "绿视率", "svf": "天空占比", "enc": "围合度",
        "gvi_k": "植被", "svf_k": "天空", "enc_k": "建筑、墙、栅栏",
        "prompt": "提示词要点（PRS-11）",
        "prompt_l": ["远离日常：心理上离开日常事务", "连贯性：有条理，容易看懂", "延展性：连成一片，可以探索",
                     "吸引力：不费力就引人注意", "每个维度给 0 到 1 的分数"],
        "dims": ["远离日常", "连贯性", "延展性", "吸引力"], "mean": "四维均值",
        "table_note": "每张照片一行，每行带状态；导出 CSV 和 GeoPackage。深圳 {sz} 行、米兰 {mi} 行都是这个格式",
        "blocks": ["自西向东 5 块，每块 {b} 张；", "轮流留出 1 块做检验"],
        "r2": "留出城区块的 R²",
        "m_cv": "视觉指标", "m_vlm": "VLM 评分", "m_prior": "VLM 评分\n+ 相似照片的人工评分",
        "r2_note": "岭回归",
        "map_note": "按 VLM 四维均值着色",
        "popup": "点选一个位置", "pop_mean": "四维均值", "pop_gvi": "绿视率", "pop_src": "署名和来源链接",
        "a_photo": "照片", "a_meta": "坐标；人工评分（可选）", "a_cv": "3 项指标", "a_vlm": "4 个评分和均值",
        "a_sz": "深圳 {sz} 行，含人工评分", "a_mi": "米兰 {mi} 行",
    },
    "en": {
        "t01": "Input data", "t02": "Visual indicators", "t03": "Vision-language model (VLM) scores",
        "t04": "Merged table", "t05": "Check against human ratings", "t06": "Spatial analysis and mapping",
        "tag05": "Shenzhen, {sz} photos", "tag06": "Milan, {mi} photos",
        "photo": "Street photo", "photo_l": ["example from", "Città Studi,", "Milan; the case", "in 02 to 04"],
        "where": "Coordinates", "where_l": ["one manifest row", "per photo; shown:", "{mi} Milan points"],
        "human": "Human ratings", "human_l": ["optional; shown:", "Shenzhen, {sz}", "points, PRS-11,", "0 to 1"],
        "seg": "Segmentation (SegFormer-B0)",
        "gvi": "Green view index", "svf": "Sky share", "enc": "Enclosure",
        "gvi_k": "vegetation", "svf_k": "sky", "enc_k": "building, wall, fence",
        "prompt": "Prompt in short (PRS-11)",
        "prompt_l": ["Being away: away from routine", "Coherence: orderly, legible", "Scope: connected, explorable",
                     "Fascination: attracts with ease", "A score from 0 to 1 for each"],
        "dims": ["Being away", "Coherence", "Scope", "Fascination"], "mean": "Mean of four",
        "table_note": "One row per photo, each with a status; written as CSV and GeoPackage. "
                      "Shenzhen ({sz} rows) and Milan ({mi} rows) share this layout",
        "blocks": ["5 blocks west to east, {b} each;", "one block held out in turn"],
        "r2": "Out-of-block R²",
        "m_cv": "Visual indicators", "m_vlm": "VLM scores", "m_prior": "VLM scores\n+ ratings of similar photos",
        "r2_note": "Ridge regression",
        "map_note": "coloured by mean VLM score",
        "popup": "Select a location", "pop_mean": "Mean", "pop_gvi": "GVI", "pop_src": "credit and source link",
        "a_photo": "photo", "a_meta": "coordinates; human ratings", "a_cv": "3 indicators",
        "a_vlm": "4 scores and mean", "a_sz": "Shenzhen, {sz} rows with ratings", "a_mi": "Milan, {mi} rows",
    },
}[LANG]

# ----------------------------------------------------------------------------------- style
ps.apply(LANG)      # with --lang zh: Arial for Latin letters and digits, an installed Chinese font for the rest
W, H = 170.0, 190.0
PANEL, TAG, INK, SUB = "#ECECEC", "#1a1a1a", ps.INK, "#8a8a8a"
GREY = "#444444"               # small grey text: one step darker than the grey of plotstyle, so that it prints clearly
FS_T, FS_B, FS_S, FS_TAG = 8.5, 8.0, 7.5, 11.0
HUMAN = ps.VERMILLION          # the one colour of human ratings in the whole figure
VLM = ps.BLUE                  # the one colour of VLM scores in the whole figure
LINE = 3.45                    # line spacing of 7.5 pt text (mm)

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
bg = fig.add_axes([0, 0, 1, 1])
bg.set_xlim(0, W), bg.set_ylim(H, 0), bg.set_axis_off()


def axes_mm(x, y, w, h):
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set_axis_off()
    return ax


def txt(x, y, s, size=FS_S, weight="normal", ha="left", va="top", color=INK, **kw):
    return bg.text(x, y, s, fontsize=size, fontweight=weight, ha=ha, va=va, color=color, linespacing=1.1, **kw)


def lines(x, y, rows, **kw):
    for i, row in enumerate(rows):
        txt(x, y + i * LINE, row, **kw)


def width_mm(s, size=FS_S, weight="normal"):
    """Width of a piece of text as drawn (mm)."""
    probe = bg.text(0, 0, s, fontsize=size, fontweight=weight)
    box = probe.get_window_extent(fig.canvas.get_renderer())
    probe.remove()
    return box.width / fig.dpi * 25.4


def panel(x, y, w, h, num, title, tag=""):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=PANEL, ec="none", zorder=1))
    bg.add_patch(Rectangle((x, y), 8.2, 6.6, fc=TAG, ec="none", zorder=2))
    bg.text(x + 4.1, y + 3.4, num, fontsize=FS_TAG, fontweight="bold", color="white", ha="center", va="center", zorder=3)
    bg.text(x + 10.0, y + 3.4, title, fontsize=FS_T, fontweight="bold", color=INK, ha="left", va="center", zorder=3)
    if tag:                                            # top right: the case this panel uses
        bg.text(x + w - 2.5, y + 3.4, tag, fontsize=FS_B, color=INK, ha="right", va="center", zorder=3)


def subbox(x, y, w, h):
    bg.add_patch(Rectangle((x, y), w, h, fc="white", ec=SUB, lw=0.4, ls=(0, (1.2, 1.6)), zorder=2))


def arrow(pts, lw=1.0, s=1.6):
    """Poly-line with an arrow head at the end of the last segment."""
    (xa, ya), (xb, yb) = pts[-2], pts[-1]
    length = float(np.hypot(xb - xa, yb - ya))
    ux, uy = (xb - xa) / length, (yb - ya) / length
    hl, hw = s * 1.15, s * 0.72
    base = (xb - ux * hl, yb - uy * hl)
    xs = [q[0] for q in pts[:-1]] + [base[0] + ux * 0.2]
    ys = [q[1] for q in pts[:-1]] + [base[1] + uy * 0.2]
    bg.plot(xs, ys, color=TAG, lw=lw, solid_capstyle="butt", solid_joinstyle="miter", zorder=5)
    bg.add_patch(Polygon([(xb, yb), (base[0] - uy * hw, base[1] + ux * hw), (base[0] + uy * hw, base[1] - ux * hw)],
                         closed=True, fc=TAG, ec="none", zorder=6))


def frame(ax, colour="#9a9a9a"):
    ax.set_axis_on()
    ax.set_xticks([]), ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True), side.set_linewidth(0.5), side.set_edgecolor(colour)


def bar(x, y, w, value, colour, h=2.4, vmax=1.0):
    """A bar from 0 to vmax: the value filled on a pale grey track."""
    bg.add_patch(Rectangle((x, y), w, h, fc="#E4E4E4", ec="none", zorder=3))
    bg.add_patch(Rectangle((x, y), w * value / vmax, h, fc=colour, ec="none", zorder=4))


# ----------------------------------------------------------------------------------- data (read only)
EX, MI, SZ, RES = ROOT / "data" / "example", ROOT / "data" / "milan", ROOT / "data" / "shenzhen", ROOT / "docs" / "results"
with tempfile.TemporaryDirectory() as scratch:      # the tool itself merges the row of the example photo; its output goes to a temporary folder
    example = run_task(EX / "manifest.csv", ROOT / "tasks" / "prs11.yaml", ROOT / "config" / "milan.yaml",
                       cv_features=EX / "cv_features.csv", vlm_scores=EX / "vlm_scores.csv",
                       out_dir=Path(scratch) / "example", make_map=False)["indicators"].iloc[0]
photo = np.asarray(Image.open(EX / "commons_citta_studi_1920.jpg").convert("RGB"))
classes = np.asarray(Image.open(EX / "segmentation_classes.png"))
id2label = {int(k): v for k, v in json.loads((EX / "segmentation_id2label.json").read_text()).items()}
overlay = ps.indicator_overlay(photo, classes, id2label)

milan = pd.read_csv(RES / "milan_indicators.csv")
top = milan.loc[milan["vlm_restorative_average"].idxmax()]
meta = json.loads((MI / "basemap_osm.json").read_text())
base = np.asarray(Image.open(MI / "basemap_osm.jpg"), dtype=float)
pale = (0.55 * base + 0.45 * 255.0).astype(np.uint8)
park = json.loads((MI / "park_outline_osm.json").read_text())["elements"][0]["geometry"]


def to_pixel(lon, lat):
    world = 256 * 2 ** meta["zoom"]
    x = (np.asarray(lon, dtype=float) + 180.0) / 360.0 * world
    y = (1.0 - np.arcsinh(np.tan(np.radians(np.asarray(lat, dtype=float)))) / np.pi) / 2.0 * world
    return x - meta["origin_px"][0], y - meta["origin_px"][1]


shenzhen = pd.read_csv(SZ / "manifest.csv").merge(pd.read_csv(SZ / "reference.csv"), on="capture_id")
shenzhen["block"] = longitude_blocks(shenzhen["lon"])
districts = gpd.read_file(ROOT / "assets" / "boundaries" / "shenzhen_districts.gpkg")
table8 = pd.read_csv(RES / "table8_model_comparison.csv")
ridge = table8[table8["model"] == "ridge"].set_index("feature_set")["r2"]
N_MI, N_SZ = len(milan), len(shenzhen)
BLOCK = int(shenzhen["block"].value_counts().iloc[0])
assert shenzhen["block"].value_counts().nunique() == 1


def milan_map(ax, colour_by_score: bool, size: float):
    ax.imshow(pale, interpolation="lanczos")
    px, py = to_pixel(milan["lon"], milan["lat"])
    gx, gy = to_pixel([p["lon"] for p in park], [p["lat"] for p in park])
    ax.fill(gx, gy, fc=ps.GREEN_FILL, ec=GREY, lw=0.5, ls=(0, (2.5, 1.5)), alpha=0.85, zorder=2)
    if colour_by_score:
        ax.scatter(px, py, c=milan["vlm_restorative_average"], cmap=ps.SEQUENTIAL, norm=Normalize(0.30, 0.60), s=size,
                   edgecolor="white", linewidths=0.3, zorder=3)
    else:
        ax.scatter(px, py, c=INK, s=size, edgecolor="white", linewidths=0.25, zorder=3)
    return px, py, (gx, gy)


def window(ax, px, py, ratio, pad=70):
    """Set the window to the given aspect ratio around all points."""
    cx, cy = (px.min() + px.max()) / 2, (py.min() + py.max()) / 2
    half_w, half_h = (px.max() - px.min()) / 2 + pad, (py.max() - py.min()) / 2 + pad
    if half_w / half_h < ratio:
        half_w = half_h * ratio
    else:
        half_h = half_w / ratio
    ax.set_xlim(cx - half_w, cx + half_w), ax.set_ylim(cy + half_h, cy - half_h)


def shenzhen_map(ax, by_block: bool):
    districts.plot(ax=ax, facecolor="#f3f3f3", edgecolor="#a8a8a8", linewidth=0.4)
    west, south, east, north = districts.total_bounds
    if by_block:
        shades = [INK, "#9a9a9a"]
        low = [shenzhen.loc[shenzhen["block"] == b, "lon"].min() for b in range(5)]
        high = [shenzhen.loc[shenzhen["block"] == b, "lon"].max() for b in range(5)]
        edges = [low[0]] + [(high[b] + low[b + 1]) / 2 for b in range(4)] + [high[4]]
        centre = [(edges[b] + edges[b + 1]) / 2 for b in range(5)]
        step = (centre[3] - centre[0]) / 3              # block numbers evenly spaced by the mean spacing of the four western blocks
        for b in range(5):
            part = shenzhen[shenzhen["block"] == b]
            ax.scatter(part["lon"], part["lat"], s=1.6, c=shades[b % 2], linewidths=0, zorder=3)
            label = centre[0] + b * step
            target = float(np.clip(label, edges[b] + 0.012, edges[b + 1] - 0.012))
            ax.text(label, north + 0.125, str(b + 1), fontsize=FS_S, ha="center", va="center", color=INK)
            ax.plot([label, target], [north + 0.082, north + 0.022], color=INK, lw=0.5, zorder=4)
            if b < 4:
                ax.plot([edges[b + 1]] * 2, [south, north + 0.012], color=INK, lw=0.5, ls=(0, (2, 1.5)), zorder=4)
    else:
        ax.scatter(shenzhen["lon"], shenzhen["lat"], s=2.2, c=HUMAN, linewidths=0, zorder=3)
    ax.set_xlim(west - 0.01, east + 0.01), ax.set_ylim(south - 0.01, (0.17 if by_block else 0.01) + north)
    ax.set_aspect(1 / np.cos(np.radians(22.6)))


# ======================================================================================= 01 input data
Y1, H1 = 0.0, 34.0
panel(0, Y1, W, H1, "01", TEXT["t01"])
by, bh = Y1 + 8.6, 23.0
TW, TH = 26.7, 20.0            # the example photo, 4:3
SQ = 20.0                      # the Milan location map is square: the points stretch further north-south than east-west
BWS = [49.5, 47.0, W - 2 * 2.5 - 2 * 2.5 - 49.5 - 47.0]   # widths of the three boxes; the third holds the enlarged Shenzhen map
bx = [2.5, 2.5 + BWS[0] + 2.5, 2.5 + BWS[0] + 2.5 + BWS[1] + 2.5]
for x, w in zip(bx, BWS, strict=True):
    subbox(x, by, w, bh)
ax = axes_mm(bx[0] + 1.5, by + 1.5, TW, TH)
ax.imshow(photo, aspect="auto", interpolation="lanczos")
txt(bx[0] + TW + 3.3, by + 1.6, TEXT["photo"], size=FS_B, weight="bold")
lines(bx[0] + TW + 3.3, by + 6.2, TEXT["photo_l"])

ax = axes_mm(bx[1] + 1.5, by + 1.5, SQ, TH)
px, py, _ = milan_map(ax, False, 3.2)
window(ax, px, py, SQ / TH)
frame(ax)
txt(bx[1] + SQ + 3.3, by + 1.6, TEXT["where"], size=FS_B, weight="bold")
lines(bx[1] + SQ + 3.3, by + 6.2, [s.format(mi=N_MI) for s in TEXT["where_l"]])

SZW = 35.0
ax = axes_mm(bx[2] + 1.0, by + 1.5, SZW, TH)
shenzhen_map(ax, False)
txt(bx[2] + SZW + 2.6, by + 1.6, TEXT["human"], size=FS_B, weight="bold", color=INK)
lines(bx[2] + SZW + 2.6, by + 6.2, [s.format(sz=N_SZ) for s in TEXT["human_l"]])

# ======================================================================================= 02、03
GAP = 8.0
Y2, H2 = Y1 + H1 + GAP, 45.5
PW = 80.5                      # width of 02 and of 03, with a channel between them
X3 = W - PW
panel(0, Y2, PW, H2, "02", TEXT["t02"])
panel(X3, Y2, PW, H2, "03", TEXT["t03"])
sy, sh = Y2 + 8.6, H2 - 8.6 - 2.5
subbox(2.5, sy, PW - 5, sh)
subbox(X3 + 2.5, sy, PW - 5, sh)

# 02: segmentation picture and the three indicators
OW, OH = 36.0, 27.0
ax = axes_mm(4.0, sy + 1.5, OW, OH)
ax.imshow(overlay, aspect="auto", interpolation="lanczos")
txt(4.0 + OW / 2, sy + OH + 2.3, TEXT["seg"], ha="center")
rx, rw = 4.0 + OW + 3.0, PW - 2.5 - 1.8 - (4.0 + OW + 3.0)
indicators = [("gvi", "GVI", ps.OVERLAY["vegetation"]), ("svf", "SVF", ps.OVERLAY["sky"]), ("enc", "enclosure", ps.OVERLAY["enclosure"])]
for i, (key, column, colour) in enumerate(indicators):
    y = sy + 1.8 + i * 10.8
    txt(rx, y, TEXT[key], weight="bold")
    txt(rx + width_mm(TEXT[key], weight="bold") + 1.2, y, column, color=GREY)      # the column name matches the header of the table in 04
    if LANG == "zh":
        txt(rx + rw, y, f"{example[column]:.3f}", weight="bold", ha="right")
        bar(rx, y + 3.6, rw, float(example[column]), colour)
    else:               # the English names are longer: the value moves from the end of the name line to the end of the bar
        txt(rx + rw, y + 3.3, f"{example[column]:.3f}", weight="bold", ha="right")
        bar(rx, y + 3.6, rw - 9.0, float(example[column]), colour)
    txt(rx, y + 6.5, TEXT[key + "_k"], color=GREY, size=FS_S)

# 03: main points of the prompt and the four scores
cx = X3 + 4.0
txt(cx, sy + 1.9, TEXT["prompt"], weight="bold")
for i, row in enumerate(TEXT["prompt_l"][:4]):
    txt(cx, sy + 7.6 + i * 4.9, row)
txt(cx, sy + 7.6 + 4 * 4.9 + 1.2, TEXT["prompt_l"][4], color=GREY)
vx = X3 + (44.5 if LANG == "zh" else 46.0)
vw = X3 + PW - 2.5 - 1.8 - vx
bg.plot([vx - 2.0, vx - 2.0], [sy + 2.0, sy + sh - 2.0], color="#b0b0b0", lw=0.4, zorder=3)
scores = [example[c] for c in ("vlm_being_away", "vlm_coherence", "vlm_scope", "vlm_fascination")]
LABEL_W = 12.4 if LANG == "zh" else 17.0
BAR_W = vw - LABEL_W - 8.2
for i, (name, value) in enumerate(zip(TEXT["dims"], scores, strict=True)):
    y = sy + 3.0 + i * 5.9
    txt(vx, y, name)
    bar(vx + LABEL_W, y + 0.3, BAR_W, float(value), VLM, h=2.2)
    txt(vx + vw, y, f"{value:.2f}", ha="right")
y = sy + 3.0 + 4 * 5.9 + 1.2
bg.plot([vx, vx + vw], [y - 1.3, y - 1.3], color="#b0b0b0", lw=0.4, zorder=3)
txt(vx, y, TEXT["mean"], weight="bold")
bar(vx + LABEL_W, y + 0.3, BAR_W, float(example["vlm_restorative_average"]), VLM, h=2.2)
txt(vx + vw, y, f"{example['vlm_restorative_average']:.2f}", ha="right", weight="bold")

# ======================================================================================= 04 merged table
Y4, H4 = Y2 + H2 + GAP, 30.5
panel(0, Y4, W, H4, "04", TEXT["t04"])
ty, th = Y4 + 8.6, H4 - 8.6 - 2.5
subbox(2.5, ty, W - 5, th)
# the first row is the example photo of 01: the numbers of 02 and 03 arrive here; the colour marks under the column names match the bars of 02 and 03
columns = [("capture_id", str, None), ("lon", "{:.5f}", None), ("lat", "{:.5f}", None),
           ("GVI", "{:.3f}", ps.OVERLAY["vegetation"]), ("SVF", "{:.3f}", ps.OVERLAY["sky"]),
           ("enclosure", "{:.3f}", ps.OVERLAY["enclosure"]), ("vlm_being_away", "{:.2f}", VLM), ("…", None, None),
           ("vlm_restorative_average", "{:.2f}", VLM), ("vlm_status", str, None)]
cells = ["…" if form is None else (str(example[name]) if form is str else form.format(example[name]))
         for name, form, _ in columns]
widths = [max(width_mm(name, weight="bold"), width_mm(cell)) for (name, _, _), cell in zip(columns, cells, strict=True)]
PAD = 2.0                                              # margin at both ends of the table
gap = min(3.2, (W - 5 - 2 * 1.6 - 2 * PAD - sum(widths)) / (len(columns) - 1))
x0 = 2.5 + (W - 5 - sum(widths) - gap * (len(columns) - 1)) / 2
ROW = 4.3
hy = ty + 2.0                                          # top of the header text
x = x0
for (name, form, colour), cell, width in zip(columns, cells, widths, strict=True):
    right = form not in (str, None)
    tx = x + width if right else x
    txt(tx, hy, name, weight="bold", ha="right" if right else "left")
    txt(tx, hy + ROW + 0.9, cell, ha="right" if right else "left", zorder=5)
    txt(x + width / 2, hy + 2 * ROW + 0.6, "…", ha="center", color=GREY)
    if colour:
        bg.add_patch(Rectangle((x, hy + 3.25), width, 0.7, fc=colour, ec="none", zorder=4))
    x += width + gap
left, right_edge = x0 - PAD, x - gap + PAD
bg.plot([left, right_edge], [hy + ROW + 0.15] * 2, color=INK, lw=0.5, zorder=4)
bg.add_patch(Rectangle((left, hy + ROW + 0.3), right_edge - left, ROW - 0.3, fc="#E6E6E6", ec="none", zorder=3))
txt(W / 2, ty + th - 4.6, TEXT["table_note"].format(sz=N_SZ, mi=N_MI), ha="center")

# ======================================================================================= 05、06
Y5, H5 = Y4 + H4 + GAP, H - (Y4 + H4 + GAP)   # 05 and 06 take the remaining height
P5 = 83.5
X6 = W - P5
panel(0, Y5, P5, H5, "05", TEXT["t05"], TEXT["tag05"].format(sz=N_SZ))
panel(X6, Y5, P5, H5, "06", TEXT["t06"], TEXT["tag06"].format(mi=N_MI))
dy, dh = Y5 + 8.6, H5 - 8.6 - 2.5
subbox(2.5, dy, P5 - 5, dh)
subbox(X6 + 2.5, dy, P5 - 5, dh)

# 05: the five blocks and three R2 values
ax = axes_mm(3.3, dy + 1.0, 38.0, 28.5)
shenzhen_map(ax, True)
lines(4.0, dy + dh - 2 * LINE - 1.4, [s.format(b=BLOCK) for s in TEXT["blocks"]])
qx = 44.5
qw = P5 - 2.5 - 1.8 - qx
track = qw - 10.0                                      # a full bar is R2 = 0.5
txt(qx, dy + 1.8, TEXT["r2"], weight="bold")
# three plain bars: grey for the visual indicators, blue for the VLM scores, vermillion where the feature set uses human ratings
models = [("m_cv", "CV (3)", "#6f6f6f"), ("m_vlm", "VLM (4)", VLM), ("m_prior", "VLM + prior (5)", HUMAN)]
y = dy + 7.2
for key, name, colour in models:
    rows = TEXT[key].split("\n")
    lines(qx, y, rows)
    y += len(rows) * LINE + 0.4
    bar(qx, y, track, float(ridge[name]), colour, vmax=0.5)
    txt(qx + qw, y - 0.3, f"{ridge[name]:.3f}", weight="bold", ha="right")
    y += 2.4 + 2.3
y -= 2.3 - 0.5                                          # ticks: 0 to 0.5
bg.plot([qx, qx + track], [y, y], color=INK, lw=0.5, zorder=4)
for value, label, ha in ((0.0, "0", "left"), (0.5, "0.5", "right")):
    at = qx + track * value / 0.5
    bg.plot([at, at], [y, y + 0.8], color=INK, lw=0.5, zorder=4)
    txt(at, y + 1.2, label, ha=ha)
txt(qx, dy + dh - LINE - 1.4, TEXT["r2_note"], color=GREY)

# 06: Milan map and pop-up
MW, MH = 30.0, dh - 1.5 - 7.8
MX = X6 + P5 - 2.5 - 4.5 - MW                          # map on the right, pop-up on the left: the highest point lies on the west side of the route, so the leader line crosses no other point
map_ax = axes_mm(MX, dy + 1.5, MW, MH)
px, py, (gx, gy) = milan_map(map_ax, True, 9.0)
window(map_ax, px, py, MW / MH, pad=60)
frame(map_ax)
by0 = dy + 1.5 + MH + 1.3                              # one line for the colour bar, one line of explanation below
cax = fig.add_axes([(MX + 7.0) / W, 1 - (by0 + 1.5) / H, (MW - 14.0) / W, 1.5 / H])
cb = fig.colorbar(ScalarMappable(norm=Normalize(0.30, 0.60), cmap=ps.SEQUENTIAL), cax=cax, orientation="horizontal")
cb.outline.set_linewidth(0.4)
cb.set_ticks([])
txt(MX, by0 + 0.75, "0.30", va="center")
txt(MX + MW, by0 + 0.75, "0.60", va="center", ha="right")
txt(MX + MW / 2, by0 + 2.4, TEXT["map_note"], ha="center")
# pop-up: the photo with the highest score
ox = X6 + 4.0
ow = 37.5
oy = dy + 1.8
txt(ox, oy, TEXT["popup"], weight="bold")
card_y = oy + 4.3
card_h = dy + dh - 1.6 - card_y
bg.add_patch(FancyBboxPatch((ox, card_y), ow, card_h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec="#8a8a8a",
                            lw=0.5, zorder=3))
pw = ow - 2.4
ph = card_h - 1.2 - 4 * LINE - 1.6
top_photo = np.asarray(Image.open(MI / top["image_path"]).convert("RGB"))
keep = int(top_photo.shape[1] * ph / pw)               # cut top and bottom to the aspect ratio of the card
crop = (top_photo.shape[0] - keep) // 2
ax = axes_mm(ox + 1.2, card_y + 1.2, pw, ph)
ax.imshow(top_photo[crop: crop + keep], aspect="auto", interpolation="lanczos")
ly = card_y + 1.2 + ph + 1.0
txt(ox + 1.4, ly, str(top["capture_id"]), weight="bold")
for i, (label, column, colour, form, weight) in enumerate([
        (TEXT["pop_mean"], "vlm_restorative_average", VLM, "{:.2f}", "bold"),
        (TEXT["pop_gvi"], "GVI", ps.OVERLAY["vegetation"], "{:.3f}", "normal")]):
    y = ly + (i + 1) * LINE
    txt(ox + 1.4, y, label, weight=weight)
    bar(ox + 13.5, y + 0.3, ow - 13.5 - 9.5, float(top[column]), colour, h=2.0)
    txt(ox + ow - 1.4, y, form.format(top[column]), ha="right", weight=weight)
txt(ox + 1.4, ly + 3 * LINE, TEXT["pop_src"], color=GREY)
# leader line from the point of this photo to the pop-up
tx, ty_px = to_pixel(top["lon"], top["lat"])
map_ax.scatter([tx], [ty_px], s=26, facecolor="none", edgecolor=INK, linewidths=0.8, zorder=4)
point = fig.transFigure.inverted().transform(map_ax.transData.transform((float(tx), float(ty_px))))
point_mm = (point[0] * W, (1 - point[1]) * H)
end = np.array([ox + ow, point_mm[1] - 6.0])
start = np.array(point_mm) + 1.3 * (end - np.array(point_mm)) / np.linalg.norm(end - np.array(point_mm))
fig.add_artist(Line2D([start[0] / W, end[0] / W], [1 - start[1] / H, 1 - end[1] / H],
                      transform=fig.transFigure, color=INK, lw=0.6, zorder=10))

# ======================================================================================= arrows
xl, xr, xc = PW / 2, X3 + PW / 2, W / 2
for x in (xl, xr):                                   # 01 to 02 and 03: the same photo
    arrow([(x, Y1 + H1 + 1.2), (x, Y2 - 1.0)])
    txt(x + 2.0, Y1 + H1 + GAP / 2, TEXT["a_photo"], va="center")
arrow([(xc, Y1 + H1 + 1.2), (xc, Y4 - 1.0)])         # 01 to 04: coordinates and human ratings, passing between 02 and 03
txt(xc + 2.0, Y1 + H1 + GAP / 2, TEXT["a_meta"], va="center")
for x, key in ((xl, "a_cv"), (xr, "a_vlm")):         # 02 and 03 to 04
    arrow([(x, Y2 + H2 + 1.2), (x, Y4 - 1.0)])
    txt(x + 2.0, Y2 + H2 + GAP / 2, TEXT[key], va="center")
for x, key in ((P5 / 2, "a_sz"), (X6 + P5 / 2, "a_mi")):   # 04 to 05 and 06
    arrow([(x, Y4 + H4 + 1.2), (x, Y5 - 1.0)])
    txt(x + 2.0, Y4 + H4 + GAP / 2, TEXT[key].format(sz=N_SZ, mi=N_MI), va="center")

stem = target("fig_framework", LANG, ARGS.out)
ps.save(fig, stem, svg=True)
smallest = min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip())
print(f"saved {stem.name}.png/.pdf/.svg  {W:.0f} x {H:.0f} mm, smallest text {smallest} pt")
print(f"numbers: GVI {example['GVI']:.3f}, SVF {example['SVF']:.3f}, enclosure {example['enclosure']:.3f}; "
      f"R2 {ridge['CV (3)']:.3f}, {ridge['VLM (4)']:.3f}, {ridge['VLM + prior (5)']:.3f}; n {N_SZ}, {N_MI}; block {BLOCK}")
