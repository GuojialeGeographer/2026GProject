"""Pictures of the 10-slide presentation, in English or Chinese.

    uv run python scripts/make_deck_figures.py              # English, docs/figures/slides/
    uv run python scripts/make_deck_figures.py --lang zh    # Chinese, report/zh/figures/slides/

The report figures are too small for a slide. The presentation therefore has its own pictures: parts cut
from the report figures and from the stored screenshots, and the block diagram, two charts and the Milan
map redrawn at slide size (text 14 to 18 pt at the size the picture has on the slide). Both languages
have the same numbers, colours and panels. English labels are longer than Chinese ones: where a label did
not fit, the margin of the chart or the width of a box is larger in English, nothing else differs.
report/build_slides.py places the pictures on the slides.

Every number is read from docs/results/. No request is sent and no key is needed. The pictures cut from
the framework figure need that figure in the same language (scripts/make_framework_figure.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import make_milan_figure as mf
import matplotlib.pyplot as plt
import milan_05_outputs as m5
import numpy as np
import pandas as pd
from figure_lang import FOLDER
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

from pyrestore import plotstyle as ps

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
SCREENS = ROOT / "docs" / "figures" / "screens"
MINUS = "\u2212"
PICTURES = ("s01_example_photo.jpg", "s03_route_blocks.png", "s05_block_diagram.png", "s06_notebook_call.png",
            "s07_correlations.png", "s08_prediction.png", "s09_milan_map.png", "s09_popup.jpg")
BIG, MID, NOTE = 18, 16, 14                        # point sizes of the text at the size the picture has on the slide

WORDS = {
    "en": {
        "panel": "{letter}   {title}",
        "indicators": {"GVI": "Green view index", "SVF": "Sky share", "enclosure": "Enclosure"},
        "dimensions": {"Being-away": "Being away", "Scope": "Scope", "Fascination": "Fascination", "Coherence": "Coherence",
                       "Mean of four": "Mean of four"},
        "r_axis": "Correlation with the human rating, r", "r_a": "Three visual indicators", "r_b": "VLM scores",
        # where the left chart starts and how wide it is (fractions of the picture): the indicator names need more room
        "r_left": (0.16, 0.285),
        "photo_sets": {"CV (3)": "Indicators (3)", "VLM (4)": "VLM scores (4)", "CV + VLM (7)": "Indicators + VLM (7)",
                       "Prior (1)": "Prior rating (1)", "VLM + prior (5)": "VLM + prior rating (5)"},
        "text_sets": {"Text (4)": "Description scores,\nno prior (4)",
                      "Text, prior in prompt (4)": "Description scores,\nprior in prompt (4)",
                      "Text, prior in prompt + VLM (8)": "Description, prior in\nprompt + VLM scores (8)"},
        "r2_axis": "Out-of-block R\u00b2", "r2_a": "Photo features and prior rating", "r2_b": "Scores of the descriptions",
        "park": "Park", "north": "N", "score": "Mean VLM score",
        "inputs": "In", "outputs": "Out",
        "blocks": {
            "ratings": ("Human ratings", "optional, per photo"), "manifest_in": ("Manifest, photos", "ids, coordinates, paths"),
            "config_in": ("Config file", "model and run settings"), "task_in": ("Task file", "prompt, output fields"),
            "manifest": ("checks manifest, files",), "config": ("settings for 2a and 2b",),
            "cv": ("three visual indicators",), "cache": ("keeps scores received",), "vlm": ("scores each photo",),
            "service": ("VLM service", "called only on", "a cache miss"), "validate": ("vs. human ratings",),
            "harmonise": ("merges on photo id, exports CSV and GeoPackage",), "map": ("spatial statistics, map",),
            "validation": ("Validation", "r, interval, mean diff."), "merged": ("Merged table", "a row per photo"),
            "benchmark": ("predicts by block",), "comparison": ("Model table", "out-of-block R\u00b2"),
            "web": ("Interactive map", "and statistics table"), "record": ("Run record", "quality report"),
        },
        # the box of the VLM service and the five boxes of the last row, wider than in Chinese (inches from the left)
        "service_column": (10.60, 12.10),
        "last_row": ((3.00, 4.58), (4.85, 6.57), (6.84, 8.32), (8.59, 10.43), (10.70, 12.10)),
    },
    "zh": {
        "panel": "{letter}\u3000{title}",
        "indicators": {"GVI": "绿视率", "SVF": "天空占比", "enclosure": "围合度"},
        "dimensions": {"Being-away": "远离日常", "Scope": "延展性", "Fascination": "吸引力", "Coherence": "连贯性",
                       "Mean of four": "四维均值"},
        "r_axis": "与人工评分的相关系数 r", "r_a": "三项视觉指标", "r_b": "VLM 评分",
        "r_left": (0.105, 0.315),
        "photo_sets": {"CV (3)": "视觉指标（3）", "VLM (4)": "VLM 评分（4）", "CV + VLM (7)": "视觉指标 + VLM 评分（7）",
                       "Prior (1)": "先验评分（1）", "VLM + prior (5)": "VLM 评分 + 先验评分（5）"},
        "text_sets": {"Text (4)": "描述评分，\n不带先验知识（4）", "Text, prior in prompt (4)": "描述评分，\n带先验知识（4）",
                      "Text, prior in prompt + VLM (8)": "描述评分带先验知识\n+ VLM 评分（8）"},
        "r2_axis": "留出城区块的 R\u00b2", "r2_a": "图像特征与先验评分", "r2_b": "文字描述评分",
        "park": "公园", "north": "北", "score": "VLM 四维均值",
        "inputs": "输入", "outputs": "输出",
        "blocks": {
            "ratings": ("人工评分表", "可选，逐张对应"), "manifest_in": ("照片清单和照片", "标识、坐标、文件路径"),
            "config_in": ("配置文件", "模型和运行设置"), "task_in": ("任务文件", "提示词和输出字段"),
            "manifest": ("检查清单和照片文件",), "config": ("向 2a、2b 提供设置",),
            "cv": ("计算三项视觉指标",), "cache": ("保存已取得的评分",), "vlm": ("请 VLM 逐张评分",),
            "service": ("VLM 服务", "仅在缓存", "未命中时调用"), "validate": ("与人工评分比较",),
            "harmonise": ("按照片标识合并，导出 CSV 和 GeoPackage",), "map": ("空间统计和交互地图",),
            "validation": ("比较结果", "r、区间、均值差"), "merged": ("合并表", "每张照片一行"),
            "benchmark": ("按城区分块预测",), "comparison": ("模型比较表", "留出城区块 R\u00b2"),
            "web": ("交互地图", "和空间统计表"), "record": ("运行记录", "含质量报告"),
        },
        "service_column": (10.72, 12.10),
        "last_row": ((3.00, 4.45), (4.80, 6.55), (6.90, 8.40), (8.70, 10.15), (10.50, 12.10)),
    },
}


def chart_style(lang: str) -> None:
    ps.apply(lang)
    plt.rcParams.update({"font.size": MID, "axes.titlesize": BIG, "axes.labelsize": BIG, "xtick.labelsize": MID,
                         "ytick.labelsize": MID, "legend.fontsize": MID, "axes.linewidth": 1.0,
                         "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 5,
                         "ytick.major.size": 5})


def save_chart(fig, path: Path) -> None:
    fig.savefig(path, dpi=200)
    plt.close(fig)


def cut(source: Path, box: tuple[int, int, int, int], target: Path, width: int = 2600,
        blank: tuple[int, int, int, int] | None = None) -> None:
    """A part of a stored picture, at most ``width`` pixels wide; ``blank`` is a box of the source painted white first."""
    picture = Image.open(source).convert("RGB")
    if blank:
        picture.paste((255, 255, 255), blank)
    picture = picture.crop(box)
    if picture.width > width:
        picture = picture.resize((width, round(picture.height * width / picture.width)), Image.LANCZOS)
    picture.save(target, quality=92)


def rows_with_intervals(ax, rows: list[tuple[str, float, float, float]], colour: str, decimals: int) -> None:
    """One row per estimate: a point, its interval, and the value written beside the interval, away from zero."""
    for k, (_label, value, low, high) in enumerate(rows):
        y = len(rows) - 1 - k
        ax.plot([low, high], [y, y], color=colour, linewidth=2.5)
        ax.scatter([value], [y], s=170, color=colour, zorder=3)
        label = f"{value:.{decimals}f}".replace("-", MINUS)
        ax.annotate(label, (low if value < 0 else high, y), xytext=(-9 if value < 0 else 9, 0), textcoords="offset points",
                    ha="right" if value < 0 else "left", va="center", fontsize=BIG, fontweight="bold")
    ax.axvline(0, color=ps.GREY, linewidth=1.2)
    ax.set_yticks(range(len(rows) - 1, -1, -1)), ax.set_yticklabels([row[0] for row in rows], color=ps.INK)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def panel_title(fig, ax, words: dict, letter: str, key: str, start: float) -> None:
    """The title of a chart, starting at ``start`` (a fraction of the picture width) in both languages."""
    left, _, wide, _ = ax.get_position().bounds
    ax.set_title(words["panel"].format(letter=letter, title=words[key]), loc="left", fontweight="bold", x=(start - left) / wide)


def correlation_chart(words: dict, path: Path) -> None:
    """Slide 7: r of the three visual indicators and of the VLM scores with the human rating."""
    t6 = pd.read_csv(RESULTS / "table6_cv_vs_human.csv").set_index("indicator")
    t7 = pd.read_csv(RESULTS / "table7_vlm_vs_human.csv").set_index("dimension")
    fig = plt.figure(figsize=(12.1, 4.2))
    left, wide = words["r_left"]
    ax = fig.add_axes([left, 0.22, wide, 0.66])
    rows_with_intervals(ax, [(label, t6.loc[key, "r"], t6.loc[key, "ci95_cell_low"], t6.loc[key, "ci95_cell_high"])
                             for key, label in words["indicators"].items()], ps.INK, 2)
    ax.set_xlim(-0.56, 0.56), ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
    ax.set_xticklabels([f"{MINUS}0.4", f"{MINUS}0.2", "0", "0.2", "0.4"])
    ax.set_xlabel(words["r_axis"])
    panel_title(fig, ax, words, "a", "r_a", 0.105 - 0.3 * 0.315)
    bx = fig.add_axes([0.63, 0.22, 0.35, 0.66])
    rows_with_intervals(bx, [(label, t7.loc[key, "r"], t7.loc[key, "ci95_cell_low"], t7.loc[key, "ci95_cell_high"])
                             for key, label in words["dimensions"].items()], ps.BLUE, 2)
    bx.set_xlim(-0.05, 0.82), bx.set_xticks([0, 0.2, 0.4, 0.6])
    bx.set_xticklabels(["0", "0.2", "0.4", "0.6"])
    bx.set_xlabel(words["r_axis"])
    panel_title(fig, bx, words, "b", "r_b", 0.63 - 0.3 * 0.35)
    save_chart(fig, path)


def prediction_chart(words: dict, path: Path) -> None:
    """Slide 8: R2 on the held-out blocks, ridge regression; photo features and description scores apart."""
    t = pd.read_csv(RESULTS / "table8_model_comparison.csv")
    t = t[t["model"] == "ridge"].set_index("feature_set")

    def rows(names: dict[str, str]) -> list[tuple[str, float, float, float]]:
        return [(label, t.loc[key, "r2"], t.loc[key, "r2_ci95_cell_low"], t.loc[key, "r2_ci95_cell_high"])
                for key, label in names.items()]

    fig = plt.figure(figsize=(12.1, 4.2))
    ax = fig.add_axes([0.235, 0.22, 0.245, 0.66])
    rows_with_intervals(ax, rows(words["photo_sets"]), ps.INK, 3)
    panel_title(fig, ax, words, "a", "r2_a", 0.235 - 0.95 * 0.245)
    bx = fig.add_axes([0.745, 0.22, 0.245, 0.66])
    rows_with_intervals(bx, rows(words["text_sets"]), ps.INK, 3)
    panel_title(fig, bx, words, "b", "r2_b", 0.745 - 0.8 * 0.245)
    for axis in (ax, bx):
        axis.set_xlim(-0.03, 0.62), axis.set_xticks([0, 0.2, 0.4, 0.6])
        axis.set_xticklabels(["0", "0.2", "0.4", "0.6"])
        axis.set_xlabel(words["r2_axis"])
    save_chart(fig, path)


def block_diagram(words: dict, path: Path) -> None:
    """Slide 5: the block diagram of the report redrawn at slide size, with the name of each module and one line on
    what it does. Boxes and arrows follow the report figure; the optional image vectors read by benchmark.py are left out."""
    width, height, tall = 12.13, 5.0, 0.66                       # inches; the picture is placed at this size
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width), ax.set_ylim(height, 0)
    ax.axis("off")
    colours = {"input": (ps.GREY_FILL, ps.RULE), "step": (ps.BLUE_FILL, ps.BLUE), "compare": (ps.VERMILLION_FILL, ps.VERMILLION),
               "output": (ps.GREEN_FILL, ps.GREEN), "outside": ("#ffffff", ps.RULE)}
    text = words["blocks"]

    def block(column: tuple[float, float], top: float, kind: str, name: str, *notes: str) -> None:
        fill, edge = colours[kind]
        ax.add_patch(FancyBboxPatch((column[0], top), column[1] - column[0], tall + 0.27 * (len(notes) - 1),
                                    boxstyle="round,pad=0,rounding_size=0.06", facecolor=fill, edgecolor=edge, linewidth=1.5,
                                    linestyle=(0, (4, 2)) if kind == "outside" else "-"))
        middle = (column[0] + column[1]) / 2
        ax.text(middle, top + 0.2, name, ha="center", va="center", fontsize=MID, fontweight="bold", color=ps.INK)
        for k, note in enumerate(notes):
            ax.text(middle, top + 0.47 + 0.27 * k, note, ha="center", va="center", fontsize=NOTE, color=ps.INK)

    def arrow(*points: tuple[float, float], dashed: bool = False, both: bool = False) -> None:
        style = (0, (3, 2)) if dashed else "-"
        if len(points) > 2:
            ax.plot(*zip(*points[:-1], strict=True), color=ps.RULE, linewidth=1.4, solid_capstyle="butt", solid_joinstyle="miter")
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops={"arrowstyle": "<|-|>" if both else "-|>", "color": ps.RULE, "linewidth": 1.4, "linestyle": style,
                                "shrinkA": 0, "shrinkB": 0, "mutation_scale": 13})

    a, b, c, d, e = (0.70, 2.60), (3.00, 5.25), (5.55, 7.80), (8.10, 10.15), words["service_column"]     # columns
    top, row1, row2, row3, bottom = 0.0, 1.14, 2.18, 3.22, 4.34                                     # upper edges of the rows
    frame = (0.58, 1.0, 10.32, 4.02)
    ax.add_patch(Rectangle(frame[:2], frame[2] - frame[0], frame[3] - frame[1], facecolor="none", edgecolor=ps.BLUE,
                           linewidth=1.5, linestyle=(0, (5, 3))))
    ax.text(0.74, row1 + 0.2, "run_task()", ha="left", va="center", fontsize=MID, fontweight="bold", color=ps.BLUE)
    ax.text(0, top + tall / 2, words["inputs"], ha="left", va="center", fontsize=MID, fontweight="bold", color=ps.INK)
    ax.text(0, bottom + tall / 2, words["outputs"], ha="left", va="center", fontsize=MID, fontweight="bold", color=ps.INK)

    block(a, top, "input", *text["ratings"])
    block(b, top, "input", *text["manifest_in"])
    block(c, top, "input", *text["config_in"])
    block(d, top, "input", *text["task_in"])
    block(b, row1, "step", "1  manifest.py", *text["manifest"])
    block(c, row1, "step", "config.py", *text["config"])
    block(b, row2, "step", "2a  cv.py", *text["cv"])
    block(c, row2, "step", "cache.py", *text["cache"])
    block(d, row2, "step", "2b  vlm.py", *text["vlm"])
    block(e, row2 - 0.135, "outside", *text["service"])
    block(a, row3, "compare", "4a  validate.py", *text["validate"])
    block((b[0], c[1]), row3, "step", "3  harmonise.py", *text["harmonise"])
    block(d, row3, "step", "4b  map.py", *text["map"])
    merged, bench, table, web, record = words["last_row"]
    block(a, bottom, "output", *text["validation"])
    block(merged, bottom, "output", *text["merged"])
    block(bench, bottom, "compare", "benchmark.py", *text["benchmark"])
    block(table, bottom, "output", *text["comparison"])
    block(web, bottom, "output", *text["web"])
    block(record, bottom, "output", *text["record"])

    mid1, mid2 = (row1 + tall + row2) / 2, (row2 + tall + row3) / 2          # between the rows, where the bent arrows run
    arrow((2.2, top + tall), (2.2, row3))                                     # human ratings to validate.py
    ax.plot([2.2], [mid2], marker="o", markersize=5, color=ps.RULE)
    arrow((2.2, mid2), (2.8, mid2), (2.8, row3 + 0.2), (b[0], row3 + 0.2))    # and, as labels, to harmonise.py
    arrow((b[0], row3 + 0.48), (a[1], row3 + 0.48))                           # merged table to validate.py
    arrow((4.125, top + tall), (4.125, row1))
    arrow((6.675, top + tall), (6.675, row1))
    arrow((9.5, top + tall), (9.5, row2))                                     # task file to vlm.py
    arrow((3.7, row1 + tall), (3.7, row2))                                    # manifest to cv.py
    arrow((4.7, row1 + tall), (4.7, mid1), (8.7, mid1), (8.7, row2))          # manifest to vlm.py
    arrow((c[1], row2 + tall / 2), (d[0], row2 + tall / 2), both=True)        # cache and vlm.py
    arrow((d[1], row2 + tall / 2), (e[0], row2 + tall / 2), dashed=True, both=True)
    arrow((4.125, row2 + tall), (4.125, row3))                                # cv.py to harmonise.py
    arrow((8.6, row2 + tall), (8.6, mid2), (7.3, mid2), (7.3, row3))          # vlm.py to harmonise.py
    arrow((c[1], row3 + tall / 2), (d[0], row3 + tall / 2))                   # harmonise.py to map.py
    arrow((1.65, row3 + tall), (1.65, bottom))
    arrow((3.72, row3 + tall), (3.72, bottom))
    arrow((merged[1], bottom + tall / 2), (bench[0], bottom + tall / 2))      # merged table to benchmark.py, outside run_task
    arrow((bench[1], bottom + tall / 2), (table[0], bottom + tall / 2))
    arrow((9.42, row3 + tall), (9.42, bottom))
    arrow((frame[2], row3 + tall / 2), (11.4, row3 + tall / 2), (11.4, bottom))   # run record of the whole call
    save_chart(fig, path)


def milan_map(words: dict, path: Path) -> None:
    """Slide 9: the 59 photos on the pale base map, coloured by the mean VLM score."""
    table = m5.merged_table()
    meta = json.loads((mf.MILAN / "basemap_osm.json").read_text())
    ox, oy = meta["origin_px"]
    base = np.asarray(Image.open(mf.MILAN / "basemap_osm.jpg"), dtype=float)
    pale = 0.5 * (0.35 * base + 0.65 * base.mean(axis=2, keepdims=True)) + 0.5 * 255.0
    x, y = mf.to_pixel(table["lon"], table["lat"], mf.ZOOM)
    x, y = x - ox, y - oy
    fig = plt.figure(figsize=(5.4, 5.15))
    ax = fig.add_axes([0.14, 0.2, 0.84, 0.79])
    ax.imshow(pale.astype(np.uint8), interpolation="lanczos")
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    half = (y.max() - y.min()) / 2 + 80
    wide = half * 0.84 * 5.4 / (0.79 * 5.15)
    ax.set_xlim(cx - wide, cx + wide), ax.set_ylim(cy + half, cy - half)
    park = json.loads((mf.MILAN / "park_outline_osm.json").read_text())["elements"][0]["geometry"]
    px, py = mf.to_pixel([p["lon"] for p in park], [p["lat"] for p in park], mf.ZOOM)
    ax.fill(px - ox, py - oy, facecolor=ps.GREEN, alpha=0.15, edgecolor="none", zorder=2)
    ax.plot(px - ox, py - oy, color=ps.INK, linewidth=1.4, linestyle=(0, (4, 2)), zorder=3)
    ax.text((px - ox).mean(), (py - oy).mean(), words["park"], ha="center", va="center", fontsize=MID, zorder=3)
    norm = Normalize(*m5.COLOUR_RANGE)
    ax.scatter(x, y, c=table[m5.MEAN], cmap=ps.SEQUENTIAL, norm=norm, s=120, edgecolor="white", linewidths=1.2, zorder=4)
    tick_x, _ = mf.to_pixel([9.195, 9.205], [45.47, 45.47], mf.ZOOM)
    _, tick_y = mf.to_pixel([9.2, 9.2], [45.468, 45.476], mf.ZOOM)
    ax.set_xticks(tick_x - ox), ax.set_xticklabels(["9.195\u00b0E", "9.205\u00b0E"])
    ax.set_yticks(tick_y - oy), ax.set_yticklabels(["45.468\u00b0N", "45.476\u00b0N"], rotation=90, va="center")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    metres_per_px = 156543.03392 * np.cos(np.radians(float(table["lat"].mean()))) / 2 ** mf.ZOOM
    bar = 200 / metres_per_px
    bx, by = cx - wide + 40, cy + half - 45
    ax.add_patch(Rectangle((bx - 14, by - 96), bar + 28, 114, facecolor="white", edgecolor="none", zorder=5))
    ax.plot([bx, bx + bar], [by, by], color=ps.INK, linewidth=3, solid_capstyle="butt", zorder=6)
    ax.text(bx + bar / 2, by - 14, "200 m", ha="center", va="bottom", fontsize=MID, zorder=6)
    nx, ny = cx - wide + 62, cy - half + 40
    ax.add_patch(Rectangle((nx - 38, ny - 16), 76, 160, facecolor="white", edgecolor="none", zorder=5))
    ax.annotate("", xy=(nx, ny - 6), xytext=(nx, ny + 62), zorder=6,
                arrowprops={"arrowstyle": "-|>", "color": ps.INK, "linewidth": 1.6, "mutation_scale": 16})
    ax.text(nx, ny + 70, words["north"], ha="center", va="top", fontsize=MID, fontweight="bold", zorder=6)
    cax = fig.add_axes([0.5, 0.075, 0.44, 0.03])
    scale = fig.colorbar(ScalarMappable(norm=norm, cmap=ps.SEQUENTIAL), cax=cax, orientation="horizontal")
    scale.set_ticks([0.30, 0.45, 0.60]), scale.set_ticklabels(["0.30", "0.45", "0.60"])
    fig.text(0.47, 0.09, words["score"], ha="right", va="center", fontsize=MID)
    save_chart(fig, path)


def pictures(lang: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    words = WORDS[lang]
    framework = FOLDER[lang] / ("fig_framework.png" if lang == "en" else "fig_framework_zh.png")
    example = Image.open(ROOT / "data" / "example" / "commons_citta_studi_1920.jpg").convert("RGB")
    example.resize((1280, round(example.height * 1280 / example.width)), Image.LANCZOS).save(out / "s01_example_photo.jpg", quality=90)
    cut(framework, (0, 985, 4015, 2075), out / "s03_route_blocks.png",          # blocks 02 and 03 of the framework figure,
        blank=(1950, 985, 2065, 2075))                                            # without the line between them
    cut(SCREENS / "notebook_call.png", (0, 0, 1620, 665), out / "s06_notebook_call.png")
    cut(mf.SCREENS / "milan_map_popup.jpg", (244, 70, 874, 672), out / "s09_popup.jpg", width=1260)   # the pop-up card alone
    chart_style(lang)
    block_diagram(words, out / "s05_block_diagram.png")
    correlation_chart(words, out / "s07_correlations.png")
    prediction_chart(words, out / "s08_prediction.png")
    milan_map(words, out / "s09_milan_map.png")
    for name in PICTURES:
        print("saved", (out / name).relative_to(ROOT) if out.is_relative_to(ROOT) else out / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", choices=["en", "zh"], default="en", help="language of the labels (default: en)")
    parser.add_argument("--out", type=Path, default=None,
                        help="folder for the pictures (default: the folder slides/ beside the report figures of that language)")
    args = parser.parse_args()
    pictures(args.lang, args.out if args.out is not None else FOLDER[args.lang] / "slides")


if __name__ == "__main__":
    main()
