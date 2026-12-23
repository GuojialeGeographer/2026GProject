"""Draw the specification diagrams of the report: Figures 4 to 9.

    uv run python scripts/make_diagrams.py
    uv run python scripts/make_diagrams.py --lang zh      # Chinese labels, to report/zh/figures/
    uv run python scripts/make_diagrams.py --only bpmn    # one diagram

Block diagram, BPMN process, entity-relationship diagram, UML state machine of one VLM request,
UML module diagram and UML use case diagram. Module, function, file and column names are the ones
used in the code; the script checks them against the package, so a renamed function stops the
drawing instead of leaving a wrong label. Every text is also checked against the box it sits in,
and nothing is drawn smaller than 7 pt (7.5 pt with Chinese labels).

Output: docs/figures/fig03 ... fig07 and fig_use_case (.png, .pdf and .svg), drawn 170 mm wide.
With --lang zh the labels come from the ZH tables below; names taken from the code (modules,
functions, files, columns) stay as they are, and the script lists every label it left untranslated.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_lang import add_arguments, target
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import pyrestore.benchmark as benchmark
import pyrestore.cache as cache
import pyrestore.config as config
import pyrestore.cv as cv
import pyrestore.harmonise as harmonise
import pyrestore.manifest as manifest
import pyrestore.map as map_module
import pyrestore.pipeline as pipeline
import pyrestore.validate as validate
import pyrestore.vlm as vlm
from pyrestore import plotstyle as ps

ROOT = Path(__file__).resolve().parents[1]
W = ps.TEXT_WIDTH_MM
INK, GREY, LINE, WHITE = ps.INK, ps.GREY, ps.RULE, "#ffffff"
BLUE, BLUE_F = ps.BLUE, ps.BLUE_FILL
RED, RED_F = ps.VERMILLION, ps.VERMILLION_FILL
GREEN, GREEN_F = ps.GREEN, ps.GREEN_FILL
GREY_F = ps.GREY_FILL
T, S = 7.5, 7.0          # title and body size in points; nothing is drawn smaller than S
LW = ps.LINE["box"]
FIT: list[tuple] = []    # (text artist, x_min, x_max) checked before saving
LANG, OUT = "en", None   # set from the command line
WORDS: dict = {}         # Chinese labels of the diagram being drawn
KEPT: set[str] = set()   # labels with Latin letters that were left as they are
DONE: set[str] = set()   # Chinese lines of boxes, already translated

# Chinese labels, one table per diagram. A key is an English label exactly as it is drawn; a tuple
# stands for the lines of one box and may be given a different number of lines. Labels that are
# not listed (module, function, file and column names) are drawn unchanged.
ZH: dict[str, dict] = {
    "block": {
        "INPUTS": "输入", "OUTPUTS": "输出",
        ("human ratings per", "capture_id (optional)"): ["每个 capture_id 的", "人工评分（可选）"],
        "manifest.csv + photos": "manifest.csv 和照片",
        ("one row per photo:", "capture_id, site_id, lon, lat,", "image_path"):
            ["每张照片一行：capture_id、", "site_id、lon、lat、", "image_path"],
        ("model, cache, image size;", "API key only in .env"): ["模型、缓存、图像尺寸；", "密钥只放在 .env"],
        ("prompt, output fields,", "mean, map settings"): ["提示词、输出字段、", "均值、地图设置"],
        "in pipeline.py": "在 pipeline.py",
        ("load_manifest: columns,", "ids, coordinates, files"): ["load_manifest：检查列、", "标识、坐标和文件"],
        ("load_config: defaults, YAML", "file; settings are passed", "to cv.py and vlm.py"):
            ["load_config：默认值加", "YAML 文件；设置传给", "cv.py 和 vlm.py"],
        ("extract_cv_batch:", "SegFormer-B0, 19 classes,", "GVI, SVF, enclosure"):
            ["extract_cv_batch：", "SegFormer-B0，19 类，", "GVI、SVF、enclosure"],
        ("Cache (SQLite), key:", "image hash, task,", "model, prompt hash"):
            ["Cache（SQLite），键：", "图像哈希、任务、", "模型、提示词哈希"],
        ("score_vlm_batch:", "prompt + photo,", "JSON reply,", "4 scores + mean"):
            ["score_vlm_batch：", "提示词加照片，", "回复为 JSON，", "4 个评分和均值"],
        ("harmonise_single: join on capture_id", "export_dataset: CSV and GeoPackage"):
            ["harmonise_single：按 capture_id 合并", "export_dataset：导出 CSV 和 GeoPackage"],
        ("local_moran,", "make_map"): ["local_moran、", "make_map"],
        ("validate_continuous:", "n, r, 95% CI,", "mean difference"): ["validate_continuous：", "n、r、95% 区间、", "平均差"],
        ("compare: 5 blocks, ridge,", "random forest; optional:", "prior rating"):
            ["compare：5 个城区块，", "岭回归和随机森林；", "可选：先验评分"],
        "image vectors": "图像向量", ("optional, e.g. CLIP",): ["可选，例如 CLIP"],
        "VLM service": "VLM 服务", ("OpenAI-", "compatible", "API"): ["OpenAI", "兼容接口"],
        "called only": "仅在缓存", "on a cache": "未命中时", "miss": "调用",
        ("per dimension: n, r,", "CI, mean difference"): ["每个维度：n、r、", "区间、平均差"],
        ("one row per photo; also", "cv_features.csv,", "vlm_scores.csv"):
            ["每张照片一行；另有", "cv_features.csv、", "vlm_scores.csv"],
        ("out-of-block R\u00b2, RMSE", "(script, notebook 01)"): ["留出城区块的 R\u00b2", "和 RMSE", "（脚本，notebook 01）"],
        ("spatial_stats.csv", "(Moran's I)"): ["spatial_stats.csv", "（莫兰指数）"],
        "run": "运行", "record": "记录",
        "input": "输入", "processing step": "处理步骤", "comparison with human ratings": "与人工评分的比较",
        "output file": "输出文件",
    },
    "bpmn": {
        "User": "用户", "PyRestore (run_task)": "PyRestore（run_task）",
        "Scoring a set of street-view photos": "街景照片批量评分",
        ("Prepare manifest.csv", "and photo files"): ["准备 manifest.csv", "和照片文件"],
        ("Choose task and config,", "call run_task"): ["选定任务和配置，", "调用 run_task"],
        ("Read the error,", "correct the input"): ["查看报错，", "改正输入"],
        ("Read the tables, open", "the map if there is one"): ["读表，", "有地图就打开"],
        "human": "有人工", "ratings": "评分吗？", "given?": "",
        ("Compare models;", "optional feature:", "prior rating"): ["比较模型；", "可选特征：", "先验评分"],
        "no": "否", "yes": "是",
        ("Check task, config, manifest", "and the given tables"): ["检查任务、配置、清单", "和传入的表"],
        "inputs valid?": "输入有效吗？",
        ("Visual indicators: read the", "table or run SegFormer-B0"): ["视觉指标：读入已有的表，", "或运行 SegFormer-B0"],
        ("VLM scores: read the given", "table or score each photo"): ["VLM 评分：读入已有的表，", "或逐张评分"],
        ("Merge tables", "on capture_id"): ["按 capture_id", "合并各表"],
        "reference table given?": "给了人工评分表吗？",
        ("Compare scores", "with human ratings"): ["把评分与", "人工评分比较"],
        "map requested and": "要求画地图，且", "enough valid scores?": "有效评分足够吗？",
        ("Global Moran's I,", "screening map"): ["计算全局莫兰指数，", "画地图"],
        ("Write tables, GeoPackage", "and run record"): ["写出各表、GeoPackage", "和运行记录"],
        "VLM service": "VLM 服务",
        "OpenAI-": "OpenAI", "compatible API,": "兼容接口，", "outside the": "在用户的", "user's computer": "电脑之外",
        "photo + prompt (cache miss only)": "照片和提示词（仅缓存未命中时）", "reply (JSON text)": "回复（JSON 文本）",
        "Notation": "图例", "start event": "开始事件", "end event": "结束事件", "task": "任务",
        "exclusive gateway": "排他网关", "(split or merge)": "（分支或汇合）", "sequence flow": "顺序流",
        "message flow": "消息流", "between pools": "（池与池之间）",
        "task repeated for each": "多实例任务：每张", "photo, one at a time": "照片一次，依次执行",
    },
    "er": {
        "HUMAN_RATING": "人工评分", "ATTRIBUTION": "署名", "Run record (one row)": "运行记录（一行）",
        "PHOTO": "照片", "MERGED_TABLE": "合并表", "TASK": "任务", "CV_FEATURES": "视觉指标", "VLM_SCORES": "VLM 评分",
        "VLM_RESPONSE": "缓存的 VLM 回复",
        "PHOTO columns": "照片表的各列", "CV_FEATURES columns": "视觉指标表的各列",
        "VLM_SCORES columns": "VLM 评分表的各列", "geometry: point, EPSG:4326": "geometry：点，EPSG:4326",
        "vlm_being_away, ... (4 scores)": "vlm_being_away 等 4 个评分", "task_id (new runs)": "task_id（新运行才有）",
        "cache/*.sqlite, table vlm_response": "cache/*.sqlite，表 vlm_response",
        "has": "有", "rated in": "有评分", "credited in": "有署名", "merged into": "并入", "describes": "描述",
        "keys": "作为键", "defines": "定义", "cached as": "缓存为",
    },
    "state": {
        "Checking cache": "查缓存",
        ("lookup by cache key, task_id,", "model and prompt_hash"): ["按缓存键、task_id、", "模型和 prompt_hash 查找"],
        "Scored": "已评分", ("vlm_status = ok,", "4 scores + mean"): ["vlm_status = ok，", "4 个评分和均值"],
        "Checking permissions": "检查许可",
        ("offline is false, file exists,", "sending allowed, key is set"): ["offline 为 false，文件存在，", "允许发送，密钥已设置"],
        "Waiting for reply": "等待回复", ("attempt k of", "max_retries"): ["第 k 次尝试，", "上限 max_retries"],
        "Validating reply": "检查回复",
        ("JSON object, 4 fields,", "each number in 0-1"): ["JSON 对象，4 个字段，", "每个数在 0 到 1 之间"],
        "Failed": "失败",
        ("vlm_status = error, message in vlm_error;", "the row stays in the table"):
            ["vlm_status = error，信息写入 vlm_error；", "这一行留在表里"],
        "[hit] / cache_hit = True": "[命中] / cache_hit = True", "[miss]": "[未命中]",
        "[all pass] /": "[全部通过] /", "k = 1; send": "k = 1；发送", "reply": "收到回复",
        "[valid] /": "[有效] /", "store reply;": "存入缓存；",
        "API error [k < max_retries] /": "接口出错 [k < max_retries] /",
        "pause; k = k + 1; send again": "等待；k = k + 1；重新发送",
        "[invalid and k < max_retries] / k = k + 1; send again": "[无效且 k < max_retries] / k = k + 1；重新发送",
        "[a check fails]": "[有一项不通过]", "API error [k = max_retries]": "接口出错 [k = max_retries]",
        "[invalid and k = max_retries]": "[无效且 k = max_retries]",
    },
    "usecase": {
        "User": "用户", ("researcher or", "student who", "runs notebooks"): ["会运行 notebook", "的研究者或学生"],
        "\u00abactor\u00bb": "\u00ab参与者\u00bb", "VLM service": "视觉语言模型服务", "OpenAI-compatible API": "OpenAI 兼容接口",
        "Reproduce the Shenzhen validation": "复现深圳的检验", "Score new photos": "给新照片评分",
        "Repeat a run from the cache": "用缓存重复一次运行", "Inspect places on the map": "在地图上查看地点",
        ("reads stored tables;", "no key, no photos"): ["读存好的表，", "不需要密钥和照片"],
        ("every photo is", "in the cache;", "no request is sent"): ["每张都在缓存里，", "不发任何请求"],
    },
    "uml": {
        "\u00abmodule\u00bb": "\u00ab模块\u00bb", "\u00abnotebooks and scripts\u00bb": "\u00abnotebook 和脚本\u00bb",
        "\u00abimport\u00bb": "\u00ab导入\u00bb", "\u00abuse\u00bb": "\u00ab调用\u00bb",
    },
}


def tr(string: str) -> str:
    """The Chinese label when Chinese is asked for and one is listed; otherwise the label itself."""
    if LANG == "en":
        return string
    if string in WORDS:
        return WORDS[string]
    if string not in DONE and re.search("[A-Za-z]", string):
        KEPT.add(string)
    return string


def tr_lines(lines) -> list[str]:
    """The lines of one box: translated as a whole when listed, otherwise line by line (in text())."""
    if LANG == "en" or tuple(lines) not in WORDS:
        return list(lines)
    DONE.update(WORDS[tuple(lines)])
    return list(WORDS[tuple(lines)])


def exists(module, *names: str) -> None:
    """Stop if a name drawn in a diagram is no longer in the code."""
    for name in names:
        if not hasattr(module, name):
            raise AttributeError(f"{module.__name__}.{name} is drawn in a diagram but does not exist")


def canvas(height_mm: float, y0: float = 0.0, words: str = ""):
    """Axes in millimetres, 170 mm wide; the drawing covers y0 to height_mm. ``words`` names the label table."""
    WORDS.clear(), DONE.clear()
    WORDS.update(ZH.get(words, {}))
    fig = ps.figure(W, height_mm - y0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(y0, height_mm)
    ax.axis("off")
    FIT.clear()
    return fig, ax


def save(fig, ax, name: str) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    problems = 0
    to_mm = ax.transData.inverted()
    for artist, x_min, x_max in FIT:
        extent = artist.get_window_extent(renderer)
        (left, _), (right, _) = to_mm.transform([(extent.x0, 0), (extent.x1, 0)])
        if left < x_min - 0.05 or right > x_max + 0.05:
            problems += 1
            print(f"  TEXT TOO WIDE in {name}: {artist.get_text()!r} {left:.1f}-{right:.1f} mm, "
                  f"room {x_min:.1f}-{x_max:.1f}")
    for artist in ax.texts:
        extent = artist.get_window_extent(renderer)
        (left, _), (right, _) = to_mm.transform([(extent.x0, 0), (extent.x1, 0)])
        if artist.get_fontsize() < S - 0.01:
            problems += 1
            print(f"  TEXT TOO SMALL in {name}: {artist.get_text()!r} {artist.get_fontsize()} pt")
        if left < 0 or right > W:
            problems += 1
            print(f"  TEXT OUTSIDE THE FIGURE in {name}: {artist.get_text()!r} {left:.1f}-{right:.1f} mm")
    stem = target(name, LANG, OUT)
    ps.save(fig, stem, svg=True)
    print("saved", stem.name, "- text checks passed" if not problems else f"- {problems} problem(s)")


def text(ax, x, y, string, *, size=None, ha="center", colour=INK, weight="normal", style="normal", room=None,
         background=False, rotation=0):
    size = S if size is None else max(size, S)
    if LANG == "zh":
        style = "normal"      # the Chinese fonts have no italic
    artist = ax.text(x, y, tr(string), ha=ha, va="center", fontsize=size, color=colour, fontweight=weight,
                     style=style, rotation=rotation, zorder=6,
                     bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.6} if background else None)
    if room is not None:
        FIT.append((artist, room[0], room[1]))
    return artist


def box(ax, x, y, w, h, title="", lines=(), *, fill=WHITE, edge=LINE, radius=1.2, dashed=False, title_size=None,
        line_gap=3.2, pad=1.0):
    """Rectangle with a bold title and lines of body text. (x, y) is the lower-left corner."""
    title_size = T if title_size is None else title_size
    lines = tr_lines(lines)
    style = f"round,pad=0,rounding_size={radius}" if radius else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=fill, edgecolor=edge, linewidth=LW,
                                linestyle=(0, (4, 2)) if dashed else "-", zorder=2))
    block = (3.6 if title else 0) + len(lines) * line_gap
    top = y + h / 2 + block / 2
    room = (x + pad, x + w - pad)
    if title:
        text(ax, x + w / 2, top - 1.7, title, size=title_size, weight="bold", room=room)
        top -= 3.6
    for i, string in enumerate(lines):
        text(ax, x + w / 2, top - line_gap / 2 - i * line_gap, string, colour=GREY, room=room)


def arrow(ax, start, end, *, dashed=False, both=False, head=5.0, open_head=False):
    style = "<|-|>" if both else ("->" if open_head else "-|>")
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=head, linewidth=LW, color=LINE,
                                 linestyle=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=4))


def path(ax, points, *, dashed=False, arrow_end=True, open_head=False):
    """Poly-line through points, with an arrow head on the last segment."""
    for a, b in zip(points[:-2], points[1:-1], strict=True):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=LINE, linewidth=LW, linestyle=(0, (3, 2)) if dashed else "-",
                solid_capstyle="round", zorder=4)
    if arrow_end:
        arrow(ax, points[-2], points[-1], dashed=dashed, open_head=open_head)
    else:
        a, b = points[-2], points[-1]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=LINE, linewidth=LW, linestyle=(0, (3, 2)) if dashed else "-",
                zorder=4)


def swatch(ax, x, y, fill, edge, label):
    ax.add_patch(Rectangle((x, y - 1.3), 4, 2.6, facecolor=fill, edgecolor=edge, linewidth=LW, zorder=3))
    text(ax, x + 5.4, y, label, ha="left", colour=GREY)


# ------------------------------------------------------------------ Figure 6: block diagram
def block_diagram() -> None:
    exists(manifest, "load_manifest")
    exists(config, "load_config")
    exists(cv, "extract_cv_batch")
    exists(vlm, "score_vlm_batch")
    exists(cache, "Cache")
    exists(harmonise, "harmonise_single", "export_dataset")
    exists(validate, "validate_continuous")
    exists(map_module, "local_moran", "make_map", "photo_map")
    exists(benchmark, "compare")
    exists(pipeline, "run_task")

    fig, ax = canvas(146, 2, "block")
    col = {"L": (3, 29), "A": (38, 38), "B": (80, 35), "C": (119, 28)}

    def centre(key):
        return col[key][0] + col[key][1] / 2

    def module(key, y, h, name, lines, fill=BLUE_F, edge=BLUE, x=None, w=None):
        box(ax, col[key][0] if x is None else x, y, col[key][1] if w is None else w, h, name, lines, fill=fill,
            edge=edge)

    # inputs
    text(ax, 2, 143.4, "INPUTS", ha="left", size=T, weight="bold")
    module("L", 124, 17, "reference.csv", ["human ratings per", "capture_id (optional)"], fill=GREY_F, edge=LINE,
           x=2, w=31)
    module("A", 124, 17, "manifest.csv + photos", ["one row per photo:", "capture_id, site_id, lon, lat,", "image_path"],
           fill=GREY_F, edge=LINE)
    module("B", 124, 17, "config/*.yaml, .env", ["model, cache, image size;", "API key only in .env"], fill=GREY_F,
           edge=LINE)
    module("C", 124, 17, "tasks/prs11.yaml", ["prompt, output fields,", "mean, map settings"], fill=GREY_F,
           edge=LINE, x=118, w=30)

    # package frame and run_task frame
    ax.add_patch(Rectangle((0.6, 35.5), 148.6, 83, facecolor="#fafafa", edgecolor=LINE, linewidth=LW, zorder=1))
    text(ax, 150.6, 116, "pyrestore/", ha="left", size=T, weight="bold")
    ax.add_patch(Rectangle((1.6, 51.5), 146.6, 61.5, facecolor="none", edgecolor=BLUE, linewidth=LW,
                           linestyle=(0, (4, 2)), zorder=1))
    lift = 0.7 if LANG == "zh" else 0.0     # the larger Chinese line must stay clear of the box below it
    text(ax, 20, 110.3 + lift, "run_task()", ha="left", colour=BLUE, weight="bold")
    text(ax, 20, 107.1 + lift, "in pipeline.py", ha="left", colour=BLUE, weight="bold")

    module("A", 94, 12, "1  manifest.py", ["load_manifest: columns,", "ids, coordinates, files"])
    module("B", 92.6, 13.4, "config.py", ["load_config: defaults, YAML", "file; settings are passed", "to cv.py and vlm.py"])
    module("A", 70, 18, "2a  cv.py", ["extract_cv_batch:", "SegFormer-B0, 19 classes,", "GVI, SVF, enclosure"])
    module("B", 70, 18, "cache.py", ["Cache (SQLite), key:", "image hash, task,", "model, prompt hash"])
    module("C", 70, 18, "2b  vlm.py", ["score_vlm_batch:", "prompt + photo,", "JSON reply,", "4 scores + mean"])
    module("A", 54.5, 11.5, "3  harmonise.py", ["harmonise_single: join on capture_id", "export_dataset: CSV and GeoPackage"],
           w=77)
    module("C", 54.5, 11.5, "4b  map.py", ["local_moran,", "make_map"])
    module("L", 54.5, 15, "4a  validate.py", ["validate_continuous:", "n, r, 95% CI,", "mean difference"], fill=RED_F,
           edge=RED)
    module("B", 37.3, 13.4, "benchmark.py", ["compare: 5 blocks, ridge,", "random forest; optional:", "prior rating"],
           fill=RED_F, edge=RED)
    box(ax, 44, 38.6, 30, 10.8, "image vectors", ["optional, e.g. CLIP"], fill=GREY_F, edge=LINE, dashed=True)
    arrow(ax, (74, 44), (80, 44))

    # external service
    box(ax, 151, 70, 18.4, 18, "VLM service", ["OpenAI-", "compatible", "API"], fill=WHITE, dashed=True)
    arrow(ax, (147, 79), (151, 79), dashed=True, both=True, head=4)
    for i, string in enumerate(["called only", "on a cache", "miss"]):
        text(ax, 160.2, 65.5 - i * 3.2, string, colour=GREY)

    # inputs to modules
    arrow(ax, (centre("L"), 124), (centre("L"), 69.5))
    arrow(ax, (centre("A"), 124), (centre("A"), 106))
    arrow(ax, (centre("B"), 124), (centre("B"), 106))
    arrow(ax, (centre("C"), 124), (centre("C"), 88))
    # reference also enters the merged table (labels=), as human_* columns
    path(ax, [(centre("L"), 91), (35, 91), (35, 62.5), (38, 62.5)])
    text(ax, centre("L") + 1.2, 76, "reference=", ha="left", colour=GREY)
    text(ax, 26.5, 93, "labels=", colour=GREY)
    # manifest to cv and vlm
    arrow(ax, (48, 94), (48, 88))
    path(ax, [(66, 94), (66, 91), (126, 91), (126, 88)])
    # vlm and cache
    arrow(ax, (115, 79), (119, 79), both=True, head=4)
    # cv, vlm to harmonise
    arrow(ax, (57, 70), (57, 66))
    path(ax, [(140, 70), (140, 68), (108, 68), (108, 66)])
    # harmonise to map, validate, benchmark
    arrow(ax, (115, 60.2), (119, 60.2))
    arrow(ax, (38, 57.5), (32, 57.5))
    arrow(ax, (97.5, 54.5), (97.5, 50.7))

    # outputs
    text(ax, 2, 31.6, "OUTPUTS", ha="left", size=T, weight="bold")

    def output(x, w, title, lines):
        box(ax, x, 10, w, 17.5, title, lines, fill=GREEN_F, edge=GREEN, title_size=7.2)

    output(2, 31, "validation_report.csv", ["per dimension: n, r,", "CI, mean difference"])
    output(37, 40, "indicators.csv / .gpkg", ["one row per photo; also", "cv_features.csv,", "vlm_scores.csv"])
    output(80.5, 34, "table8_*.csv", ["out-of-block R\u00b2, RMSE", "(script, notebook 01)"])
    output(116.5, 28.5, "screening_map.html", ["spatial_stats.csv", "(Moran's I)"])
    output(146.3, 23.2, "provenance.csv", ["quality_report.csv", "run_manifest.json"])
    arrow(ax, (centre("L"), 54.5), (centre("L"), 27.5))
    arrow(ax, (40.5, 54.5), (40.5, 27.5))
    arrow(ax, (97.5, 37.3), (97.5, 27.5))
    arrow(ax, (131, 54.5), (131, 27.5))
    path(ax, [(148.2, 54), (158, 54), (158, 27.5)])
    text(ax, 159.2, 40.5, "run", ha="left", colour=GREY)
    text(ax, 159.2, 37.3, "record", ha="left", colour=GREY)
    # legend
    swatch(ax, 2, 4.6, GREY_F, LINE, "input")
    swatch(ax, 20, 4.6, BLUE_F, BLUE, "processing step")
    swatch(ax, 52, 4.6, RED_F, RED, "comparison with human ratings")
    swatch(ax, 104, 4.6, GREEN_F, GREEN, "output file")
    save(fig, ax, "fig03_block_diagram")


# ------------------------------------------------------------------ Figure 4: BPMN
def gateway(ax, x, y, r=3.2):
    """Exclusive gateway."""
    ax.add_patch(Polygon([(x - r, y), (x, y + r), (x + r, y), (x, y - r)], closed=True, facecolor=WHITE,
                         edgecolor=LINE, linewidth=LW, zorder=3))
    k = r * 0.36
    ax.plot([x - k, x + k], [y - k, y + k], color=INK, linewidth=1.1, zorder=4)
    ax.plot([x - k, x + k], [y + k, y - k], color=INK, linewidth=1.1, zorder=4)


def multi_instance(ax, x, y, sequential=True):
    """BPMN multi-instance marker, centred on (x, y): three lines, horizontal when the instances run one after
    another and vertical when they run in parallel. score_vlm_batch() takes the images one after another."""
    for k in (-0.75, 0.0, 0.75):
        if sequential:
            ax.plot([x - 1.3, x + 1.3], [y + k, y + k], color=INK, linewidth=1.0, solid_capstyle="butt", zorder=6)
        else:
            ax.plot([x + k, x + k], [y - 1.1, y + 1.1], color=INK, linewidth=1.0, solid_capstyle="butt", zorder=6)


def message(ax, start, end):
    """BPMN message flow: dashed, small open circle at the source, open arrow head at the target."""
    direction = 1 if end[0] > start[0] else -1
    ax.add_patch(Circle((start[0] + direction * 0.8, start[1]), 0.8, facecolor=WHITE, edgecolor=LINE,
                        linewidth=LW, zorder=5))
    arrow(ax, (start[0] + direction * 1.6, start[1]), end, dashed=True, open_head=True)


def bpmn() -> None:
    fig, ax = canvas(171, 1, "bpmn")
    top, bottom = 165, 3
    right = 129
    ax.add_patch(Rectangle((0.8, bottom), right - 0.8, top - bottom + 4, facecolor=WHITE, edgecolor=LINE,
                           linewidth=LW, zorder=1))
    for name, x, w in [("User", 7.5, 34), ("PyRestore (run_task)", 41.5, right - 41.5)]:
        ax.add_patch(Rectangle((x, bottom), w, top - bottom + 4, facecolor="none", edgecolor=LINE, linewidth=LW,
                               zorder=1))
        ax.add_patch(Rectangle((x, top - 2), w, 6, facecolor=GREY_F, edgecolor=LINE, linewidth=LW, zorder=1))
        text(ax, x + w / 2, top + 1, name, size=T, weight="bold")
    ax.add_patch(Rectangle((0.8, bottom), 6.7, top - bottom + 4, facecolor=GREY_F, edgecolor=LINE, linewidth=LW,
                           zorder=1))
    pool = "Scoring a set of street-view photos"
    if LANG == "zh":      # Chinese reads top to bottom with upright characters
        ax.text(4.15, (top + bottom) / 2 + 2, "\n".join(tr(pool)), ha="center", va="center", fontsize=T,
                fontweight="bold", color=INK, linespacing=1.25, zorder=6)
    else:
        text(ax, 4.15, (top + bottom) / 2 + 2, pool, size=T, weight="bold", rotation=90)

    def task(x, y, w, lines, fill=BLUE_F, edge=BLUE, h=10, repeated=False):
        if not repeated:
            box(ax, x - w / 2, y - h / 2, w, h, "", lines, fill=fill, edge=edge, radius=1.8)
            return
        box(ax, x - w / 2, y - h / 2, w, h, fill=fill, edge=edge, radius=1.8)
        box(ax, x - w / 2, y - h / 2 + 2.6, w, h - 2.6, "", lines, fill="none", edge="none")
        multi_instance(ax, x, y - h / 2 + 1.9)

    ux, sx, bx = 24.5, 62, 109.5      # user column, main column, optional-step column
    rows = {"start": 158.5, "prepare": 147.5, "load": 134, "valid": 121.5, "cv": 109.5, "vlm": 96.5, "merge": 83.5,
            "ref": 72.5, "join1": 64, "map": 55.5, "join2": 47, "write": 36}
    half = 5
    # user lane
    ax.add_patch(Circle((ux, rows["start"]), 2.3, facecolor=WHITE, edgecolor=INK, linewidth=LW, zorder=3))
    task(ux, rows["prepare"], 31, ["Prepare manifest.csv", "and photo files"], fill=GREY_F, edge=LINE)
    task(ux, rows["load"], 31, ["Choose task and config,", "call run_task"], fill=GREY_F, edge=LINE)
    task(ux, rows["valid"], 31, ["Read the error,", "correct the input"], fill=GREY_F, edge=LINE)
    task(ux, rows["write"], 31, ["Read the tables, open", "the map if there is one"], fill=GREY_F, edge=LINE)
    # optional last step: the model comparison, for images that have human ratings
    gateway(ax, ux, 24.5)
    text(ax, ux - 4.4, 27.9, "human", ha="right", colour=GREY)
    text(ax, ux - 4.4, 24.7, "ratings", ha="right", colour=GREY)
    text(ax, ux - 4.4, 21.5, "given?", ha="right", colour=GREY)
    task(ux, 11.0, 31, ["Compare models;", "optional feature:", "prior rating"], fill=RED_F, edge=RED, h=13)
    end_x = ux + 11.5
    ax.add_patch(Circle((end_x, 24.5), 2.3, facecolor=WHITE, edgecolor=INK, linewidth=2.2, zorder=3))
    arrow(ax, (ux + 3.2, 24.5), (end_x - 2.4, 24.5))
    text(ax, ux + 6.0, 26.4, "no", colour=GREY)
    arrow(ax, (ux, 21.3), (ux, 17.5))
    text(ax, ux + 1.4, 19.3, "yes", ha="left", colour=GREY)
    arrow(ax, (end_x, 17.5), (end_x, 22.1))
    arrow(ax, (ux, rows["start"] - 2.3), (ux, rows["prepare"] + half))
    arrow(ax, (ux, rows["prepare"] - half), (ux, rows["load"] + half))
    arrow(ax, (ux, rows["valid"] + half), (ux, rows["load"] - half))
    arrow(ax, (ux, rows["write"] - half), (ux, 27.7))
    # main column
    task(sx, rows["load"], 36, ["Check task, config, manifest", "and the given tables"])
    arrow(ax, (ux + 15.5, rows["load"]), (sx - 18, rows["load"]))
    gateway(ax, sx, rows["valid"])
    arrow(ax, (sx, rows["load"] - half), (sx, rows["valid"] + 3.2))
    text(ax, sx + 4.6, rows["valid"], "inputs valid?", ha="left", colour=GREY)
    arrow(ax, (sx - 3.2, rows["valid"]), (ux + 15.5, rows["valid"]))
    text(ax, 49, rows["valid"] + 2, "no", colour=GREY)
    task(sx, rows["cv"], 36, ["Visual indicators: read the", "table or run SegFormer-B0"])
    arrow(ax, (sx, rows["valid"] - 3.2), (sx, rows["cv"] + half))
    text(ax, sx + 1.6, rows["valid"] - 5.2, "yes", ha="left", colour=GREY)
    exists(vlm, "score_vlm_batch")
    task(sx, rows["vlm"], 36, ["VLM scores: read the given", "table or score each photo"], h=12, repeated=True)
    arrow(ax, (sx, rows["cv"] - half), (sx, rows["vlm"] + 6))
    task(sx, rows["merge"], 36, ["Merge tables", "on capture_id"])
    arrow(ax, (sx, rows["vlm"] - 6), (sx, rows["merge"] + half))
    gateway(ax, sx, rows["ref"])
    arrow(ax, (sx, rows["merge"] - half), (sx, rows["ref"] + 3.2))
    text(ax, sx + 4.6, rows["ref"] + 2.4, "reference table given?", ha="left", colour=GREY)
    task(bx, rows["ref"], 34, ["Compare scores", "with human ratings"], fill=RED_F, edge=RED)
    arrow(ax, (sx + 3.2, rows["ref"]), (bx - 17, rows["ref"]))
    text(ax, sx + 7.5, rows["ref"] - 2, "yes", colour=GREY)
    gateway(ax, sx, rows["join1"])
    arrow(ax, (sx, rows["ref"] - 3.2), (sx, rows["join1"] + 3.2))
    text(ax, sx - 1.6, rows["ref"] - 4.3, "no", ha="right", colour=GREY)
    path(ax, [(bx, rows["ref"] - half), (bx, rows["join1"]), (sx + 3.2, rows["join1"])])
    gateway(ax, sx, rows["map"])
    arrow(ax, (sx, rows["join1"] - 3.2), (sx, rows["map"] + 3.2))
    text(ax, sx + 4.6, rows["map"] + 5.4, "map requested and", ha="left", colour=GREY)
    text(ax, sx + 4.6, rows["map"] + 2.3, "enough valid scores?", ha="left", colour=GREY)
    task(bx, rows["map"], 34, ["Global Moran's I,", "screening map"])
    arrow(ax, (sx + 3.2, rows["map"]), (bx - 17, rows["map"]))
    text(ax, sx + 7.5, rows["map"] - 2, "yes", colour=GREY)
    gateway(ax, sx, rows["join2"])
    arrow(ax, (sx, rows["map"] - 3.2), (sx, rows["join2"] + 3.2))
    text(ax, sx - 1.6, rows["map"] - 4.3, "no", ha="right", colour=GREY)
    path(ax, [(bx, rows["map"] - half), (bx, rows["join2"]), (sx + 3.2, rows["join2"])])
    task(sx, rows["write"], 36, ["Write tables, GeoPackage", "and run record"])
    arrow(ax, (sx, rows["join2"] - 3.2), (sx, rows["write"] + half))
    arrow(ax, (sx - 18, rows["write"]), (ux + 15.5, rows["write"]))
    # second pool: the VLM service, drawn as a black box
    px, pw = 146, 23.2
    ax.add_patch(Rectangle((px, 89.5), pw, 25.5, facecolor=WHITE, edgecolor=LINE, linewidth=LW, zorder=1))
    ax.add_patch(Rectangle((px, 109), pw, 6, facecolor=GREY_F, edgecolor=LINE, linewidth=LW, zorder=1))
    text(ax, px + pw / 2, 112, "VLM service", size=T, weight="bold")
    for i, string in enumerate(["OpenAI-", "compatible API,", "outside the", "user's computer"]):
        text(ax, px + pw / 2, 104.5 - i * 3.3, string, colour=GREY, room=(px + 0.6, px + pw - 0.6))
    message(ax, (sx + 18, rows["vlm"] + 2), (px, rows["vlm"] + 2))
    message(ax, (px, rows["vlm"] - 2), (sx + 18, rows["vlm"] - 2))
    text(ax, 105, rows["vlm"] + 4.2, "photo + prompt (cache miss only)", colour=GREY)
    text(ax, 105, rows["vlm"] - 4.2, "reply (JSON text)", colour=GREY)
    # legend, outside the pools
    lx, ly = 134, 67
    text(ax, lx - 1, ly, "Notation", ha="left", weight="bold")
    ax.add_patch(Circle((lx + 1.5, ly - 5), 1.6, facecolor=WHITE, edgecolor=INK, linewidth=LW, zorder=3))
    text(ax, lx + 6.5, ly - 5, "start event", ha="left", colour=GREY)
    ax.add_patch(Circle((lx + 1.5, ly - 10), 1.6, facecolor=WHITE, edgecolor=INK, linewidth=2.0, zorder=3))
    text(ax, lx + 6.5, ly - 10, "end event", ha="left", colour=GREY)
    box(ax, lx - 1, ly - 16.6, 5, 3.2, radius=0.8, fill=BLUE_F, edge=BLUE)
    text(ax, lx + 6.5, ly - 15, "task", ha="left", colour=GREY)
    multi_instance(ax, lx + 1.5, ly - 41.5)
    text(ax, lx + 6.5, ly - 41.5, "task repeated for each", ha="left", colour=GREY)
    text(ax, lx + 6.5, ly - 44.7, "photo, one at a time", ha="left", colour=GREY)
    gateway(ax, lx + 1.5, ly - 20, r=2.2)
    text(ax, lx + 6.5, ly - 20, "exclusive gateway", ha="left", colour=GREY)
    text(ax, lx + 6.5, ly - 23.2, "(split or merge)", ha="left", colour=GREY)
    arrow(ax, (lx - 1, ly - 28), (lx + 4.4, ly - 28), head=4)
    text(ax, lx + 6.5, ly - 28, "sequence flow", ha="left", colour=GREY)
    message(ax, (lx - 1, ly - 33), (lx + 4.4, ly - 33))
    text(ax, lx + 6.5, ly - 33, "message flow", ha="left", colour=GREY)
    text(ax, lx + 6.5, ly - 36.2, "between pools", ha="left", colour=GREY)
    save(fig, ax, "fig04_bpmn")


# ------------------------------------------------------------------ Figure 5: ER diagram
def entity(ax, x, y_top, w, name, source, rows, *, fill=BLUE_F, edge=BLUE, row_h=3.5, dashed=False,
           attribute_x=10.2):
    """Entity as a table. rows = [(key_mark, attribute)]. Returns the y of the bottom edge."""
    head = 8.6
    h = head + len(rows) * row_h + 1.6
    y = y_top - h
    style = (0, (4, 2)) if dashed else "-"
    ax.add_patch(Rectangle((x, y), w, h, facecolor=WHITE, edgecolor=edge, linewidth=LW, linestyle=style, zorder=2))
    ax.add_patch(Rectangle((x, y_top - head), w, head, facecolor=fill, edgecolor=edge, linewidth=LW, linestyle=style,
                           zorder=2))
    text(ax, x + w / 2, y_top - 2.7, name, size=T, weight="bold", room=(x + 1, x + w - 1))
    text(ax, x + w / 2, y_top - 6.2, source, colour=GREY, room=(x + 0.8, x + w - 0.8))
    for i, (mark, attribute) in enumerate(rows):
        yy = y_top - head - 2.5 - i * row_h
        if mark:
            text(ax, x + 1.2, yy, mark, ha="left", colour=RED, weight="bold")
        text(ax, x + (attribute_x if not dashed else 1.6), yy, attribute, ha="left",
             room=(x + (attribute_x if not dashed else 1.6), x + w - 0.5))
    return y


def er_diagram() -> None:
    """Keys and the main columns only; the data dictionary of the report lists the rest."""
    for column in ("site_id", "capture_id", "image_path", "lon", "lat"):
        assert column in manifest.REQUIRED_COLUMNS
    for column in ("source", "licence"):
        assert column in manifest.OPTIONAL_COLUMNS
    fig, ax = canvas(109, 0, "er")
    xl, wl, xc, wc, xr, wr = 1.5, 46, 62.5, 45, 121, 47.5
    top, mid, low = 107, 71, 30
    entity(ax, xl, top, wl, "HUMAN_RATING", "data/shenzhen/reference.csv", [
        ("PK FK", "capture_id"), ("", "Being-away, Coherence,"), ("", "Scope, Fascination"), ("", "Average")],
        fill=RED_F, edge=RED)
    entity(ax, xl, 72, wl, "ATTRIBUTION", "data/milan/attribution.csv", [
        ("PK FK", "capture_id"), ("", "setting"), ("", "source_url, credit"), ("", "licence")], fill=RED_F, edge=RED)
    entity(ax, xl, 40, wl, "Run record (one row)", "provenance.csv", [
        ("", "task_id, task_version,"), ("", "vlm_model, cv_model,"), ("", "request_hash, created_at,"),
        ("", "n_records, validation_status")], fill=GREEN_F, edge=GREEN, dashed=True)
    image_bottom = entity(ax, xc, top, wc, "PHOTO", "manifest.csv", [
        ("PK", "capture_id"), ("", "site_id"), ("", "image_path"), ("", "lon, lat"), ("", "source, licence")])
    entity(ax, xc, mid - 2, wc, "MERGED_TABLE", "indicators.csv / indicators.gpkg", [
        ("PK FK", "capture_id"), ("", "PHOTO columns"), ("", "CV_FEATURES columns"), ("", "VLM_SCORES columns"),
        ("", "geometry: point, EPSG:4326")], fill=GREEN_F, edge=GREEN)
    entity(ax, xc, low, wc, "TASK", "tasks/prs11.yaml", [
        ("PK", "id"), ("", "version"), ("", "prompt.template"), ("", "output_fields"), ("", "derived_fields")],
        fill=GREY_F, edge=LINE)
    entity(ax, xr, top, wr, "CV_FEATURES", "cv_features.csv", [
        ("PK FK", "capture_id"), ("", "GVI"), ("", "SVF"), ("", "enclosure"), ("", "cv_status")])
    scores_bottom = entity(ax, xr, mid, wr, "VLM_SCORES", "vlm_scores.csv", [
        ("PK FK", "capture_id"), ("", "vlm_being_away, ... (4 scores)"), ("", "vlm_restorative_average"),
        ("", "vlm_model, prompt_hash"), ("", "vlm_status"), ("FK", "task_id (new runs)")])
    entity(ax, xr, low, wr, "VLM_RESPONSE", "cache/*.sqlite, table vlm_response", [
        ("PK", "cache_key"), ("PK FK", "task_id"), ("PK", "model"), ("PK", "prompt_hash"), ("", "response_json")],
        fill=GREY_F, edge=LINE)

    cr, rl = xc + wc, xl + wl   # right edge of the centre column, right edge of the left column
    mx = (cr + xr) / 2          # x of the vertical links between the centre and right columns

    def link(points, labels, verb, verb_at, dashed=False):
        path(ax, points, arrow_end=False, dashed=dashed)
        for string, (lx, ly) in labels:
            text(ax, lx, ly, string)
        text(ax, verb_at[0], verb_at[1], verb, colour=GREY, style="italic", background=True)

    link([(cr, 93), (xr, 93)], [("1", (cr + 1.6, 95)), ("0..1", (xr - 3.2, 95))], "has", (mx, 90.6))
    link([(cr, 84), (mx, 84), (mx, 56), (xr, 56)], [("1", (cr + 1.6, 86)), ("0..1", (xr - 3.2, 58))], "has", (mx, 70))
    link([(xc, 93), (rl, 93)], [("1", (xc - 1.6, 95)), ("0..1", (rl + 3.2, 95))], "rated in", (55, 90.6))
    link([(xc, 84), (55, 84), (55, 60), (rl, 60)], [("1", (xc - 1.6, 86)), ("0..1", (rl + 3.2, 62))], "credited in",
         (55, 72))
    link([(85, image_bottom), (85, mid - 2)], [("1", (86.8, image_bottom - 1.9)), ("1", (86.8, mid - 0.1))], "merged into",
         (85, (image_bottom + mid - 2) / 2))
    link([(rl, 28), (55, 28), (55, 46), (xc, 46)], [], "describes", (55, 37), dashed=True)
    link([(cr, 14), (xr, 14)], [("1", (cr + 1.6, 16)), ("0..n", (xr - 3.4, 16))], "keys", (mx, 11.6))
    link([(98, low), (98, 34), (mx, 34), (mx, 46), (xr, 46)], [("1", (99.8, 32)), ("0..n", (xr - 3.4, 48))],
         "defines", (mx, 40))
    link([(145, low), (145, scores_bottom)], [("0..1", (148.6, low + 1.9)), ("0..n", (148.6, scores_bottom - 1.9))],
         "cached as", (145, (low + scores_bottom) / 2 + 0.2))
    save(fig, ax, "fig05_er_diagram")


# ------------------------------------------------------------------ Figure 7: state machine
def state_diagram() -> None:
    exists(vlm, "analyse_images", "parse_response", "validate_response_object", "request_hash")
    exists(cache, "scene_cache_key")
    fig, ax = canvas(97, 5, "state")

    def state(x, y, w, title, lines=(), fill=BLUE_F, edge=BLUE):
        h = 7.6 + 3.2 * len(lines)
        box(ax, x - w / 2, y - h / 2, w, h, title, lines, fill=fill, edge=edge, radius=2.6)

    ya, yb, yc = 86, 54, 18
    half = 7.0   # half height of a state with two lines of text
    ax.add_patch(Circle((3.5, ya), 1.9, facecolor=INK, edgecolor=INK, zorder=3))
    state(28, ya, 40, "Checking cache", ["lookup by cache key, task_id,", "model and prompt_hash"])
    state(142, ya, 34, "Scored", ["vlm_status = ok,", "4 scores + mean"], fill=GREEN_F, edge=GREEN)
    state(28, yb, 44, "Checking permissions", ["offline is false, file exists,", "sending allowed, key is set"])
    state(82, yb, 30, "Waiting for reply", ["attempt k of", "max_retries"])
    state(130, yb, 34, "Validating reply", ["JSON object, 4 fields,", "each number in 0-1"])
    state(70, yc, 60, "Failed", ["vlm_status = error, message in vlm_error;", "the row stays in the table"],
          fill=RED_F, edge=RED)
    ax.add_patch(Circle((160, yc - 3), 2.6, facecolor=WHITE, edgecolor=INK, linewidth=LW, zorder=3))
    ax.add_patch(Circle((160, yc - 3), 1.5, facecolor=INK, edgecolor=INK, zorder=4))

    arrow(ax, (5.4, ya), (8, ya), open_head=True)
    arrow(ax, (48, ya), (125, ya), open_head=True)
    text(ax, 86.5, ya + 2.2, "[hit] / cache_hit = True", colour=GREY)
    arrow(ax, (28, ya - half), (28, yb + half), open_head=True)
    text(ax, 29.6, 70, "[miss]", ha="left", colour=GREY)
    arrow(ax, (50, yb), (67, yb), open_head=True)
    text(ax, 58.5, yb + 5.2, "[all pass] /", colour=GREY)
    text(ax, 58.5, yb + 2.1, "k = 1; send", colour=GREY)
    arrow(ax, (97, yb), (113, yb), open_head=True)
    text(ax, 105, yb + 2.2, "reply", colour=GREY)
    arrow(ax, (140, yb + half), (140, ya - half), open_head=True)
    for i, string in enumerate(["[valid] /", "store reply;", "cache_hit = False"]):
        text(ax, 141.6, 73.6 - i * 3.2, string, ha="left", colour=GREY)
    # retries
    ax.add_patch(FancyArrowPatch((75, yb + half), (89, yb + half), arrowstyle="->", mutation_scale=5, linewidth=LW,
                                 color=LINE, connectionstyle="arc3,rad=-1.25", shrinkA=0, shrinkB=0, zorder=4))
    for i, string in enumerate(["API error [k < max_retries] /", "pause; k = k + 1; send again"]):
        text(ax, 94.5, 74.8 - i * 3.2, string, ha="left", colour=GREY)
    path(ax, [(124, yb - half), (124, 40.5), (88, 40.5), (88, yb - half)], open_head=True)
    text(ax, 106, 38.3, "[invalid and k < max_retries] / k = k + 1; send again", colour=GREY)
    # failures
    path(ax, [(28, yb - half), (28, yc), (40, yc)], open_head=True)
    text(ax, 26.4, 33, "[a check fails]", ha="right", colour=GREY)
    arrow(ax, (74, yb - half), (74, yc + half), open_head=True)
    text(ax, 72.4, 33, "API error [k = max_retries]", ha="right", colour=GREY)
    path(ax, [(144, yb - half), (144, yc + 3), (100, yc + 3)], open_head=True)
    text(ax, 122, yc + 5.2, "[invalid and k = max_retries]", colour=GREY)
    # final state
    arrow(ax, (100, yc - 3), (157.4, yc - 3), open_head=True)
    path(ax, [(159, ya), (167.5, ya), (167.5, yc - 3), (162.6, yc - 3)], open_head=True)
    save(fig, ax, "fig06_state_diagram")


# ------------------------------------------------------------------ Figure 8: UML module diagram
def uml() -> None:
    members = {
        "pipeline": (pipeline, ["run_task(source, task, config, ...)"]),
        "manifest": (manifest, ["load_manifest(manifest, check_files)", "manifest_from_directory(images_dir)"]),
        "config": (config, ["load_config(path, overrides)"]),
        "cv": (cv, ["extract_cv_batch(manifest, cfg)", "extract_cv_features(image_path, cfg)",
                    "segment_shares(image_path, model_id)", "segment_map(image_path, model_id)"]),
        "vlm": (vlm, ["load_task(task)", "score_vlm_batch(inputs, task, cfg)", "analyse_images(paths, task, cfg)",
                      "parse_response(content, task)", "request_hash(task, cfg)"]),
        "cache": (cache, ["scene_cache_key(image_paths)", "Cache.get(key, task_id, model, hash)",
                          "Cache.put(key, ..., response, raw)"]),
        "harmonise": (harmonise, ["harmonise_single(manifest, cv, vlm)", "to_geodataframe(table)",
                                  "export_dataset(gdf, out_dir)", "quality_summary(table)"]),
        "validate": (validate, ["validate_continuous(pred,", "    reference, mapping)"]),
        "map": (map_module, ["local_moran(gdf, value_col, k)", "make_map(gdf, value_col, out_html)",
                             "photo_map(table, value_col, out_html,", "    image_dir, ...)"]),
        "benchmark": (benchmark, ["compare(table, target, feature_sets,", "    blocks, similarity, ...)",
                                  "similar_place_rating(similarity, ...)", "cell_bootstrap(cells, statistic)"]),
        "plotstyle": (ps, ["apply(), save(fig, stem)", "indicator_overlay(photo, classes, ...)"]),
    }
    for module, signatures in members.values():
        for signature in signatures:
            name = signature.strip().split("(")[0]
            if signature.startswith(" "):
                continue
            if name.startswith("Cache."):
                exists(cache.Cache, name.split(".")[1])
            else:
                exists(module, name)

    fig, ax = canvas(152, 12, "uml")
    width, row, head = 51.5, 3.5, 9.4
    inset = 0.9 if LANG == "zh" else 1.5    # at 7.5 pt the longest signature needs the extra 0.6 mm

    def height(n_rows):
        return head + row * n_rows + 1.8

    def classifier(x, y_top, stereotype, name, rows, fill=BLUE_F, edge=BLUE, plus=True):
        """UML classifier box: a name compartment with a stereotype, and one compartment of operations."""
        h = height(len(rows))
        y = y_top - h
        ax.add_patch(Rectangle((x, y), width, h, facecolor=WHITE, edgecolor=edge, linewidth=LW, zorder=2))
        ax.add_patch(Rectangle((x, y_top - head), width, head, facecolor=fill, edgecolor=edge, linewidth=LW, zorder=2))
        text(ax, x + width / 2, y_top - 2.7, f"\u00ab{stereotype}\u00bb", colour=GREY)
        text(ax, x + width / 2, y_top - 6.3, name, size=T, weight="bold")
        for i, signature in enumerate(rows):
            continued = signature.startswith(" ")
            label = ("      " if continued else ("+ " if plus else "")) + signature.strip()
            text(ax, x + inset, y_top - head - 2.7 - i * row, label, ha="left", room=(x + inset, x + width - 0.4))
        return y

    def module(key, x, y_top, **kwargs):
        return classifier(x, y_top, "module", f"pyrestore.{key}", members[key][1], **kwargs)

    xa, xb, xc = 1.5, 59.5, 117
    clients_bottom = classifier(xb, 150, "notebooks and scripts", "notebooks/, scripts/",
                                ["01_shenzhen_validation.ipynb", "02_milan_demo.ipynb",
                                 "shenzhen_tables.py, milan_0*.py"], fill=GREY_F, edge=LINE, plus=False)
    module("map", xa, 122)
    plotstyle_bottom = module("plotstyle", xa, 150)
    pipeline_bottom = module("pipeline", xb, 119, fill=GREEN_F, edge=GREEN)
    module("benchmark", xc, 122, fill=RED_F, edge=RED)
    module("cv", xa, 86)
    module("config", xb, 86)
    vlm_bottom = module("vlm", xc, 86)
    module("validate", xa, 58)
    module("manifest", xb, 64)
    module("harmonise", xb, 40)
    module("cache", xc, 49)

    def uses(points):
        path(ax, points, dashed=True, open_head=True)

    mid = xb + width / 2
    # notebooks and scripts use run_task, benchmark and photo_map
    uses([(mid, clients_bottom), (mid, 119)])
    uses([(xb, 141), (xa + width, 141)])                                   # figure scripts use plotstyle
    uses([(xb, 130), (xa + 44, 130), (xa + 44, 122)])
    uses([(xa + 12, 122), (xa + 12, plotstyle_bottom)])                    # map imports plotstyle
    text(ax, xa + 13.6, (122 + plotstyle_bottom) / 2, "\u00abimport\u00bb", ha="left", colour=GREY)
    uses([(xb + width, 141), (xc + 26, 141), (xc + 26, 122)])
    text(ax, xa + 42.6, 126, "\u00abuse\u00bb", ha="right", colour=GREY)
    text(ax, xc + 28, 132, "\u00abuse\u00bb", ha="left", colour=GREY)
    text(ax, mid + 1.6, 126.2 if LANG == "zh" else 127, "\u00abuse\u00bb", ha="left", colour=GREY)
    # pipeline imports seven modules; every line ends on the module it needs
    uses([(xb, 110), (xa + width, 110)])                                   # map
    uses([(mid, pipeline_bottom), (mid, 86)])                              # config
    uses([(xb + 4, pipeline_bottom), (xb + 4, 96), (xa + 26, 96), (xa + 26, 86)])           # cv
    uses([(xb + 10, pipeline_bottom), (xb + 10, 93.5), (55.2, 93.5), (55.2, 50), (xa + width, 50)])   # validate
    uses([(xb + 16, pipeline_bottom), (xb + 16, 91), (57.4, 91), (57.4, 56), (xb, 56)])        # manifest
    uses([(xb + 46, pipeline_bottom), (xb + 46, 96), (xc + 26, 96), (xc + 26, 86)])         # vlm
    uses([(xb + 40, pipeline_bottom), (xb + 40, 92.5), (114, 92.5), (114, 28), (xb + width, 28)])   # harmonise
    text(ax, mid + 1.6, 98.6, "\u00abimport\u00bb", ha="left", colour=GREY)
    # vlm imports cache
    uses([(xc + 26, vlm_bottom), (xc + 26, 49)])
    text(ax, xc + 28, (vlm_bottom + 49) / 2, "\u00abimport\u00bb", ha="left", colour=GREY)
    save(fig, ax, "fig07_uml_modules")


# ------------------------------------------------------------------ UML use case diagram
USE_CASES = [("UC1", "Reproduce the Shenzhen validation"), ("UC2", "Score new photos"),
             ("UC3", "Repeat a run from the cache"), ("UC4", "Inspect places on the map")]


def use_case() -> None:
    """The four use cases of the report table, the user and the VLM service.

    Only UC2 reaches the VLM service: UC1 reads stored tables and UC3 is answered from the cache. None of
    the four includes or extends another one in the code, so no such arrow is drawn.
    """
    exists(pipeline, "run_task")
    exists(map_module, "photo_map")
    fig, ax = canvas(78, 0, "usecase")
    left, right, bottom, top = 34, 131, 2.5, 75.5
    ax.add_patch(Rectangle((left, bottom), right - left, top - bottom, facecolor=WHITE, edgecolor=LINE, linewidth=LW,
                           zorder=1))
    text(ax, (left + right) / 2, top - 3.4, "PyRestore", size=T, weight="bold")
    # the user, as a stick figure
    ux, uy = 15, 44
    ax.add_patch(Circle((ux, uy + 4.6), 1.7, facecolor=WHITE, edgecolor=INK, linewidth=LW, zorder=3))
    for a, b in [((ux, uy + 2.9), (ux, uy - 1.4)), ((ux - 3.2, uy + 1.4), (ux + 3.2, uy + 1.4)),
                 ((ux, uy - 1.4), (ux - 2.6, uy - 5.4)), ((ux, uy - 1.4), (ux + 2.6, uy - 5.4))]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, linewidth=LW, solid_capstyle="round", zorder=3)
    text(ax, ux, uy - 8.4, "User", size=T, weight="bold")
    for i, string in enumerate(tr_lines(["researcher or", "student who", "runs notebooks"])):
        text(ax, ux, uy - 12.2 - i * 3.2, string, colour=GREY, room=(0.5, left - 4))
    # the use cases
    cx, w, h = 68, 54, 11.5
    rows = dict(zip([key for key, _ in USE_CASES], [61.5, 46.0, 30.5, 15.0], strict=True))
    for key, name in USE_CASES:
        y = rows[key]
        ax.add_patch(Ellipse((cx, y), w, h, facecolor=BLUE_F, edgecolor=BLUE, linewidth=LW, zorder=2))
        text(ax, cx, y + 1.7, key, size=T, weight="bold")
        text(ax, cx, y - 1.7, name, room=(cx - w / 2 + 3.5, cx + w / 2 - 3.5))
        ax.plot([ux + 4.2, cx - w / 2], [uy + 1.4, y], color=LINE, linewidth=LW, zorder=1.5)
    # the VLM service: an actor that is a system, drawn as a box
    ax0, aw, ah = 137, 32.2, 15
    y2 = rows["UC2"]
    box(ax, ax0, y2 - ah / 2, aw, ah, radius=0)
    text(ax, ax0 + aw / 2, y2 + 4.2, "\u00abactor\u00bb", colour=GREY)
    text(ax, ax0 + aw / 2, y2 + 0.5, "VLM service", size=T, weight="bold", room=(ax0 + 0.8, ax0 + aw - 0.8))
    text(ax, ax0 + aw / 2, y2 - 3.6, "OpenAI-compatible API", colour=GREY, room=(ax0 + 0.8, ax0 + aw - 0.8))
    ax.plot([cx + w / 2, ax0], [y2, y2], color=LINE, linewidth=LW, zorder=1.5)

    def note(key, lines):
        """UML comment with a folded corner, tied to its use case by a dashed line."""
        lines = tr_lines(lines)
        x, nw, nh, fold = 102, 26.5, 3.2 * len(lines) + 2.6, 2.0
        y = rows[key]
        ax.add_patch(Polygon([(x, y - nh / 2), (x + nw, y - nh / 2), (x + nw, y + nh / 2 - fold),
                              (x + nw - fold, y + nh / 2), (x, y + nh / 2)], closed=True, facecolor=GREY_F,
                             edgecolor=LINE, linewidth=LW, zorder=2))
        ax.plot([x + nw - fold, x + nw - fold, x + nw], [y + nh / 2, y + nh / 2 - fold, y + nh / 2 - fold],
                color=LINE, linewidth=LW, zorder=3)
        for i, string in enumerate(lines):
            text(ax, x + nw / 2, y + (len(lines) - 1) * 1.6 - i * 3.2, string, colour=GREY, room=(x + 0.8, x + nw - 0.8))
        ax.plot([cx + w / 2, x], [y, y], color=LINE, linewidth=LW, linestyle=(0, (3, 2)), zorder=1.5)

    note("UC1", ["reads stored tables;", "no key, no photos"])
    note("UC3", ["every photo is", "in the cache;", "no request is sent"])
    save(fig, ax, "fig_use_case")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    parser.add_argument("--only", choices=["block", "bpmn", "er", "state", "uml", "use_case"], default=None,
                        help="draw one diagram and leave the others as they are")
    args = parser.parse_args()
    LANG, OUT = args.lang, args.out
    if LANG == "zh":
        T, S = 8.0, ps.MIN_SIZE_ZH
    ps.apply(LANG)
    plt.rcParams["mathtext.default"] = "regular"
    drawings = {"block": block_diagram, "bpmn": bpmn, "er": er_diagram, "state": state_diagram, "uml": uml,
                "use_case": use_case}
    for key, draw in drawings.items():
        if args.only in (None, key):
            draw()
    if KEPT:
        print(f"{len(KEPT)} labels kept as in the code:", "; ".join(sorted(KEPT)))
