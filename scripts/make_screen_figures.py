"""Draw the three figures made of screenshots: what a user sees, what a run writes, and the upload page.

    uv run python scripts/make_screen_figures.py              # English, docs/figures/
    uv run python scripts/make_screen_figures.py --lang zh    # Chinese, report/zh/figures/
    uv run python scripts/make_screen_figures.py --capture    # run the demo notebook and take the screenshots again
    uv run python scripts/make_screen_figures.py --only upload --lang zh    # one figure

fig_ux_panels shows three places where a user meets the tool: a call in a notebook with the table it
returns, the pop-up of the interactive map, and the error raised for a manifest without the ``lat``
column. fig_run_outputs shows the first rows of the merged table of the Milan run and its quality
report, without any code.

The screenshots are real: ``--capture`` writes a four-cell notebook, runs it on the stored Milan tables
(no model is called), exports it with nbconvert and photographs single cells with headless Chrome. The
notebook runs in a temporary folder that stands for a fresh clone in the home directory, so the paths
in the error message read ``~/PyRestore/...`` and not the paths of this computer. The pop-up is the
screenshot that Figure 16 uses (scripts/make_milan_figure.py --capture). Without ``--capture`` the
figures are put together from the pictures stored in docs/figures/screens/.

fig_upload_page shows the local upload page (upload_app.py) after two photos of the Milan case were
analysed, and the pop-up of its map. ``--capture`` does not take these two screenshots again, because
every photo costs one request to the scoring service: upload_page.png and upload_page_map.png were taken
from the running page with headless Chrome (window 1000 CSS pixels wide, two screenshot pixels per CSS
pixel) and cut to the part shown. The uploaded files were data/milan/images/kv_2220122.jpg and
kv_2221999.jpg with the position of the manifest added as EXIF. The scores are the replies to the two
requests of the first capture; when the page gained its photo check the screenshots were taken again with
a local stand-in for the scoring service that returned those replies, so no new request was made.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from figure_lang import add_arguments, target
from PIL import Image

from pyrestore import plotstyle as ps

ROOT = Path(__file__).resolve().parents[1]
SCREENS = ROOT / "docs" / "figures" / "screens"
CHROME_PATHS = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium"]
SCALE = 3                                   # screenshot pixels per CSS pixel
CELLS = {
    "notebook_call": '''from pyrestore import run_task

result = run_task(
    "data/milan/manifest.csv", "tasks/prs11.yaml",
    "config/milan.yaml",
    cv_features="data/milan/cv_features.csv",
    vlm_scores="data/milan/vlm_scores.csv",
    make_map=False)
columns = ["capture_id", "GVI",
           "vlm_restorative_average", "vlm_status"]
result["indicators"][columns].head()''',
    "merged_table_cv": '''columns = ["capture_id", "lon", "lat", "GVI", "SVF", "enclosure", "cv_status"]
result["indicators"][columns].head()''',
    "merged_table_vlm": '''columns = ["capture_id", "vlm_being_away", "vlm_coherence", "vlm_scope", "vlm_fascination",
           "vlm_restorative_average", "vlm_status"]
result["indicators"][columns].head()''',
    "quality_report": 'result["quality"]',
    "manifest_error": 'result = run_task("my_city/manifest.csv", "tasks/prs11.yaml", "config/new_city.yaml")',
}
# name: (window width in CSS pixels, show the code?)
SHOTS = {"notebook_call": (540, True), "merged_table_cv": (880, False), "merged_table_vlm": (880, False),
         "quality_report": (880, False), "manifest_error": (880, True)}


def chrome() -> str:
    for candidate in CHROME_PATHS:
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    raise SystemExit("Google Chrome was not found; the stored screenshots in docs/figures/screens/ can be used instead")


def run_notebook(work: Path) -> Path:
    """Run the demo notebook in a stand-in for a fresh clone at ~/PyRestore and export it as a web page."""
    import nbformat
    import pandas as pd
    from nbclient import NotebookClient

    home = work / "home"
    clone = home / "PyRestore"
    (clone / "my_city").mkdir(parents=True)
    for name in ("pyrestore", "tasks", "config", "data"):
        (clone / name).symlink_to(ROOT / name, target_is_directory=True)
    manifest = pd.read_csv(ROOT / "data" / "milan" / "manifest.csv")
    manifest.drop(columns=["lat"]).to_csv(clone / "my_city" / "manifest.csv", index=False)

    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source) for source in CELLS.values()])
    before = {name: os.environ.get(name) for name in ("HOME", "PYTHONPATH")}
    os.environ.update({"HOME": str(home), "PYTHONPATH": str(clone)})
    try:
        NotebookClient(notebook, timeout=600, kernel_name="python3", allow_errors=True,
                       resources={"metadata": {"path": str(clone)}}).execute()
    finally:
        for name, value in before.items():
            os.environ.pop(name, None) if value is None else os.environ.update({name: value})
    assert notebook.cells[-1].outputs[0]["ename"] == "ValueError"
    assert all(output["output_type"] != "error" for cell in notebook.cells[:-1] for output in cell.outputs)
    path = work / "demo.ipynb"
    nbformat.write(notebook, path)
    converter = ([sys.executable, "-m", "nbconvert"] if shutil.which("uvx") is None
                 else ["uvx", "--from", "nbconvert", "jupyter-nbconvert"])
    subprocess.run([*converter, "--to", "html", "--output", "demo.html", str(path)], check=True, capture_output=True)
    return work / "demo.html"


def capture() -> None:
    SCREENS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        page = run_notebook(work).read_text(encoding="utf-8")
        page = re.sub(r'<script src="https?://[^"]*"></script>', "", page)     # nothing is fetched from the network
        for number, (name, (width, with_code)) in enumerate(SHOTS.items(), start=1):
            style = (f".jp-Cell:not(:nth-child({number})) {{display: none}} body {{margin: 0; padding: 4px 0}} "
                     ".jp-Notebook {padding: 0}")
            if not with_code:
                style += " .jp-Cell-inputWrapper, .jp-OutputPrompt {display: none}"
            single = work / f"{name}.html"
            single.write_text(page.replace("</head>", f"<style>{style}</style></head>"), encoding="utf-8")
            raw = work / f"{name}.png"
            command = [chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                       f"--force-device-scale-factor={SCALE}", f"--window-size={width},2400",
                       f"--user-data-dir={work / 'chrome'}", "--virtual-time-budget=8000",
                       "--run-all-compositor-stages-before-draw", f"--screenshot={raw}", single.as_uri()]
            for attempt in range(3):        # headless Chrome now and then fails to exit; try again
                try:
                    subprocess.run(command, check=True, capture_output=True, timeout=90)
                    break
                except subprocess.TimeoutExpired:
                    if attempt == 2:
                        raise
            picture = Image.open(raw).convert("RGB")
            rows = np.flatnonzero((np.asarray(picture) < 250).any(axis=(1, 2)))
            picture.crop((0, 0, picture.width, min(picture.height, rows.max() + 14 * SCALE))).save(SCREENS / f"{name}.png")
            print("captured", name, picture.width, "x", rows.max() + 14 * SCALE)


# Crops are in screenshot pixels (left, top, right, bottom); marks are (number, x, y) as fractions of the panel.
POPUP_CROP = (236, 0, 896, 949)             # the pop-up of docs/figures/screens/milan_map_popup.jpg
ERROR_TOP = (0, 0, 2640, 345)               # the call, the traceback header and the line of the call
ERROR_END = (0, 2512, 2640, 2642)           # the message
WORDS = {
    "en": {"ux_a": "a   A call in a notebook and the table it returns", "ux_b": "b   Pop-up of the interactive map",
           "ux_c": "c   Error for a manifest without the lat column",
           "left_out": "\u2026 three frames of the call stack are left out here \u2026",
           "out_a": "a   First five rows of the merged table: position and visual indicators (top), VLM scores (bottom)",
           "out_b": "b   Quality report",
           "up_a": "a   Upload page: consent, photos and the table of results",
           "up_b": "b   Pop-up of the map on the page"},
    "zh": {"ux_a": "a　notebook 里的一次调用和返回的表", "ux_b": "b　交互地图的弹出框", "ux_c": "c　清单缺 lat 列时的报错",
           "left_out": "……（中间三层调用栈从略）……",
           "out_a": "a　合并表的前五行：上为位置和视觉指标，下为 VLM 评分", "out_b": "b　质量报告",
           "up_a": "a　上传页面：同意选项、照片和结果表", "up_b": "b　页面中地图的弹出框"},
}
W = ps.TEXT_WIDTH_MM
TITLE = 5.0                                 # height of a panel title (mm)


class Page:
    """A figure laid out in millimetres from the top left, built downwards from pictures of known width."""

    def __init__(self, height: float):
        self.height = height
        self.fig = plt.figure(figsize=(W / 25.4, height / 25.4))

    def title(self, x: float, y: float, string: str) -> None:
        self.fig.text(x / W, 1 - (y + 0.6) / self.height, string, ha="left", va="top", fontsize=ps.SIZE["title"],
                      fontweight="bold", color=ps.INK)

    def picture(self, image: Image.Image, x: float, y: float, w: float, frame: bool = True, marks=()) -> float:
        """Place a picture w mm wide with its top left corner at (x, y); return its height in mm."""
        h = w * image.height / image.width
        ax = self.fig.add_axes([x / W, 1 - (y + h) / self.height, w / W, h / self.height])
        ax.imshow(np.asarray(image), interpolation="lanczos", aspect="auto")
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(frame), spine.set_color(ps.GREY), spine.set_linewidth(ps.LINE["axis"])
        for number, fx, fy in marks:
            ax.text(fx, 1 - fy, str(number), transform=ax.transAxes, ha="center", va="center", fontsize=ps.SIZE["tick"],
                    fontweight="bold", color="white", zorder=5,
                    bbox={"boxstyle": "circle,pad=0.22", "facecolor": ps.VERMILLION, "edgecolor": "white", "linewidth": 0.6})
        return h


def screen(name: str) -> Image.Image:
    path = next(SCREENS.glob(f"{name}.*"), None)
    if path is None:
        raise SystemExit(f"docs/figures/screens/{name} is missing: run this script with --capture")
    return Image.open(path).convert("RGB")


def ux_panels(lang: str, out: Path | None) -> None:
    words = WORDS[lang]
    call, popup, error = screen("notebook_call"), screen("milan_map_popup").crop(POPUP_CROP), screen("manifest_error")
    top, end = error.crop(ERROR_TOP), error.crop(ERROR_END)
    wa, gap = 108.0, 4.0
    wb = W - wa - gap
    row = max(wa * call.height / call.width, wb * popup.height / popup.width)
    scale = W / error.width
    h_top, h_end, pause = top.height * scale, end.height * scale, 5.0
    page = Page(TITLE + row + 3.0 + TITLE + h_top + pause + h_end + 0.3)
    page.title(0, 0, words["ux_a"])
    page.picture(call, 0.15, TITLE, wa - 0.3, marks=[(1, 0.335, 0.168), (2, 0.87, 0.618)])
    page.title(wa + gap, 0, words["ux_b"])
    page.picture(popup, wa + gap, TITLE, wb - 0.15, marks=[(1, 0.61, 0.365), (2, 0.60, 0.702)])
    y = TITLE + row + 3.0
    page.title(0, y, words["ux_c"])
    y += TITLE
    page.picture(top, 0.15, y, W - 0.3, marks=[(1, 0.945, 0.895)])
    page.fig.text(0.5, 1 - (y + h_top + pause / 2) / page.height, words["left_out"], ha="center", va="center",
                  fontsize=ps.SIZE["tick"], color=ps.GREY)
    page.picture(end, 0.15, y + h_top + pause, W - 0.3, marks=[(2, 0.43, 0.71)])
    ps.save(page.fig, target("fig_ux_panels", lang, out))
    print("saved fig_ux_panels,", f"{page.height:.0f} mm high")


def run_outputs(lang: str, out: Path | None) -> None:
    words = WORDS[lang]
    tables = [screen("merged_table_cv"), screen("merged_table_vlm")]
    quality = screen("quality_report")
    scale = W / tables[0].width
    heights = [table.height * scale for table in tables]
    page = Page(TITLE + sum(heights) + 1.0 + 3.0 + TITLE + quality.height * scale + 0.3)
    page.title(0, 0, words["out_a"])
    y = TITLE
    for table, h in zip(tables, heights, strict=True):
        page.picture(table, 0, y, W, frame=False)
        y += h + 1.0
    y += 2.0
    page.title(0, y, words["out_b"])
    page.picture(quality, 0, y + TITLE, W, frame=False)
    ps.save(page.fig, target("fig_run_outputs", lang, out))
    print("saved fig_run_outputs,", f"{page.height:.0f} mm high")


def upload_page(lang: str, out: Path | None) -> None:
    words = WORDS[lang]
    form, popup = screen("upload_page"), screen("upload_page_map")
    gap = 4.0
    # two panels of the same height that fill the text width together
    ratio_a, ratio_b = form.height / form.width, popup.height / popup.width
    wa = (W - gap - 0.3) * ratio_b / (ratio_a + ratio_b)
    wb = W - gap - 0.3 - wa
    page = Page(TITLE + wa * ratio_a + 0.3)
    page.title(0, 0, words["up_a"])
    page.picture(form, 0.15, TITLE, wa, marks=[(1, 0.44, 0.377), (2, 0.47, 0.495), (3, 0.16, 0.729)])
    page.title(wa + gap, 0, words["up_b"])
    page.picture(popup, wa + gap + 0.15, TITLE, wb)
    ps.save(page.fig, target("fig_upload_page", lang, out))
    print("saved fig_upload_page,", f"{page.height:.0f} mm high")


FIGURES = {"ux": ux_panels, "outputs": run_outputs, "upload": upload_page}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    parser.add_argument("--capture", action="store_true", help="run the demo notebook and take the screenshots again")
    parser.add_argument("--only", choices=sorted(FIGURES), help="draw one figure (default: all three)")
    arguments = parser.parse_args()
    if arguments.capture:
        capture()
    ps.apply(arguments.lang)
    for name, draw in FIGURES.items():
        if arguments.only in (None, name):
            draw(arguments.lang, arguments.out)
