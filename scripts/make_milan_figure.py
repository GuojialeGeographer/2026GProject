"""Figure 16: the Milan demonstration as a map and as a pop-up of the interactive map.

    uv run python scripts/make_milan_figure.py              # compose the figure from the stored files
    uv run python scripts/make_milan_figure.py --capture    # fetch the base map and take the screenshots again
    uv run python scripts/make_milan_figure.py --lang zh    # Chinese labels; the screenshot stays as the software shows it

Panel a is a static map of the 59 photos on a pale OpenStreetMap base map. Panel b is a screenshot
of what a user sees after a click: one pop-up of the interactive map. ``--capture`` needs a network
connection and Google Chrome; it writes data/milan/basemap_osm.jpg and docs/figures/screens/. The
screenshot is printed at 800 CSS pixels = 170 mm, so the 12 px text of the map is 7 pt on paper.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import milan_05_outputs as m5
import numpy as np
import pandas as pd
from figure_lang import add_arguments, target
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from PIL import Image

from pyrestore import plotstyle as ps

ROOT = Path(__file__).resolve().parents[1]
SCREENS = ROOT / "docs" / "figures" / "screens"
WORK = ROOT / "outputs" / "screens"
MILAN = ROOT / "data" / "milan"
ZOOM = 16                                  # zoom level of the base-map tiles
POPUP_PHOTO = "kv-2219915"                 # the photo with the highest mean score
MAP_WINDOW = (800, 620)                    # CSS pixels; screenshots are taken at twice this size
POPUP_CROP = (236, 0, 936, 900)            # the pop-up and the points below it, in screenshot pixels
CHROME_PATHS = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium"]
WORDS = {
    "en": {"north": "N", "score": "Mean VLM score", "a": "a   The {n} photos by mean VLM score",
           "b": "b   Pop-up of the interactive map"},
    "zh": {"north": "北", "score": "VLM 四维均值", "a": "a　{n} 张照片的 VLM 四维均值", "b": "b　交互地图的弹出框"},
}


def chrome() -> str:
    for candidate in CHROME_PATHS:
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    raise SystemExit("Google Chrome was not found; the stored screenshots in docs/figures/screens/ can be used instead")


def screenshot(page: Path, target: Path, width: int, height: int, wait_ms: int) -> None:
    subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size={width},{height}", f"--virtual-time-budget={wait_ms}",
                    "--run-all-compositor-stages-before-draw", f"--screenshot={target}", page.as_uri()],
                   check=True, capture_output=True)


def to_pixel(lon, lat, zoom: int):
    """Web Mercator pixel coordinates at a zoom level (256 px tiles)."""
    world = 256 * 2 ** zoom
    x = (np.asarray(lon, dtype=float) + 180.0) / 360.0 * world
    y = (1.0 - np.arcsinh(np.tan(np.radians(np.asarray(lat, dtype=float)))) / np.pi) / 2.0 * world
    return x, y


def fetch_basemap(table: pd.DataFrame) -> None:
    """Download the OpenStreetMap tiles under the photos once and store them as one picture."""
    x, y = to_pixel(table["lon"], table["lat"], ZOOM)
    margin = 330.0
    tx0, tx1 = int((x.min() - margin) // 256), int((x.max() + margin) // 256)
    ty0, ty1 = int((y.min() - margin) // 256), int((y.max() + margin) // 256)
    canvas = Image.new("RGB", (256 * (tx1 - tx0 + 1), 256 * (ty1 - ty0 + 1)))
    for i in range(tx0, tx1 + 1):
        for j in range(ty0, ty1 + 1):
            request = urllib.request.Request(f"https://tile.openstreetmap.org/{ZOOM}/{i}/{j}.png",
                                             headers={"User-Agent": "pyrestore-figure/0.3"})
            canvas.paste(Image.open(urllib.request.urlopen(request, timeout=60)).convert("RGB"),
                         (256 * (i - tx0), 256 * (j - ty0)))
    canvas.save(MILAN / "basemap_osm.jpg", quality=88)
    (MILAN / "basemap_osm.json").write_text(json.dumps(
        {"zoom": ZOOM, "origin_px": [256 * tx0, 256 * ty0], "credit": "Base map (c) OpenStreetMap contributors"}, indent=1))


def capture() -> None:
    WORK.mkdir(parents=True, exist_ok=True), SCREENS.mkdir(parents=True, exist_ok=True)
    table = m5.merged_table()
    fetch_basemap(table)
    m5.write_map(table, WORK / "milan_map_popup.html", open_popup=POPUP_PHOTO)
    screenshot(WORK / "milan_map_popup.html", WORK / "map_popup.png", *MAP_WINDOW, wait_ms=40000)
    Image.open(WORK / "map_popup.png").convert("RGB").save(SCREENS / "milan_map_popup.jpg", quality=90)

    print("base map and screenshots written")


def static_map(fig, table: pd.DataFrame, left: float, bottom: float, w: float, h: float, width: float, height: float,
               words: dict[str, str]):
    """The photos on a pale base map, with park outline, coordinates, scale bar and north arrow."""
    meta = json.loads((MILAN / "basemap_osm.json").read_text())
    ox, oy = meta["origin_px"]
    base = np.asarray(Image.open(MILAN / "basemap_osm.jpg"), dtype=float)
    pale = 0.5 * (0.35 * base + 0.65 * base.mean(axis=2, keepdims=True)) + 0.5 * 255.0
    x, y = to_pixel(table["lon"], table["lat"], ZOOM)
    x, y = x - ox, y - oy
    ax = fig.add_axes([left / width, bottom / height, w / width, h / height])
    ax.imshow(pale.astype(np.uint8), interpolation="lanczos")
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    half_h = (y.max() - y.min()) / 2 + 95
    half_w = half_h * w / h
    ax.set_xlim(cx - half_w, cx + half_w), ax.set_ylim(cy + half_h, cy - half_h)
    park = json.loads((MILAN / "park_outline_osm.json").read_text())["elements"][0]["geometry"]
    px, py = to_pixel([p["lon"] for p in park], [p["lat"] for p in park], ZOOM)
    ax.fill(px - ox, py - oy, facecolor=ps.GREEN, alpha=0.13, edgecolor="none", zorder=2)
    ax.plot(px - ox, py - oy, color=ps.INK, linewidth=0.8, linestyle=(0, (4, 2)), zorder=3)
    ax.text((px - ox).mean(), (py - oy).mean(), "Giardini Indro\nMontanelli", ha="center", va="center",
            fontsize=ps.SIZE["note"], color=ps.INK, style="italic", zorder=3)
    norm = Normalize(*m5.COLOUR_RANGE)
    ax.scatter(x, y, c=table[m5.MEAN], cmap=ps.SEQUENTIAL, norm=norm, s=34, edgecolor="white", linewidths=0.8, zorder=4)
    # coordinates on the frame
    lon_ticks, lat_ticks = [9.195, 9.200], [45.468, 45.472, 45.476]
    tick_x, _ = to_pixel(lon_ticks, [45.47] * len(lon_ticks), ZOOM)
    _, tick_y = to_pixel([9.2] * len(lat_ticks), lat_ticks, ZOOM)
    ax.set_xticks(tick_x - ox), ax.set_xticklabels([f"{v:.3f}\u00b0E" for v in lon_ticks], fontsize=ps.SIZE["note"])
    ax.set_yticks(tick_y - oy), ax.set_yticklabels([f"{v:.3f}\u00b0N" for v in lat_ticks], fontsize=ps.SIZE["note"])
    ax.tick_params(length=2, width=0.5, pad=1.5)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(ps.GREY)
    # scale bar and north arrow
    metres_per_px = 156543.03392 * np.cos(np.radians(float(table["lat"].mean()))) / 2 ** ZOOM
    bar = 200 / metres_per_px
    bx, by = cx - half_w + 0.06 * 2 * half_w, cy + half_h - 0.06 * 2 * half_h
    ax.add_patch(Rectangle((bx - 10, by - 44), bar + 20, 58, facecolor="white", edgecolor="none", zorder=5))
    ax.plot([bx, bx + bar], [by, by], color=ps.INK, linewidth=1.6, solid_capstyle="butt", zorder=6)
    ax.text(bx + bar / 2, by - 8, "200 m", ha="center", va="bottom", fontsize=ps.SIZE["note"], zorder=6)
    nx, ny = cx - half_w + 0.07 * 2 * half_w, cy - half_h + 0.05 * 2 * half_h
    ax.add_patch(Rectangle((nx - 16, ny - 8), 32, 66, facecolor="white", edgecolor="none", zorder=5))
    ax.annotate("", xy=(nx, ny - 2), xytext=(nx, ny + 30), zorder=6,
                arrowprops={"arrowstyle": "-|>", "color": ps.INK, "linewidth": 1.0, "mutation_scale": 7})
    ax.text(nx, ny + 34, words["north"], ha="center", va="top", fontsize=ps.SIZE["note"], fontweight="bold", zorder=6)
    # colour scale below the map, where it hides no photo
    bar_w = 24.0
    bar_left = left + w - bar_w - 2.0
    cax = fig.add_axes([bar_left / width, (bottom - 4.3) / height, bar_w / width, 2.0 / height])
    scale = fig.colorbar(ScalarMappable(norm=norm, cmap=ps.SEQUENTIAL), cax=cax, orientation="horizontal")
    scale.set_ticks([0.30, 0.45, 0.60]), scale.set_ticklabels(["0.30", "0.45", "0.60"])
    scale.ax.tick_params(labelsize=ps.SIZE["note"], length=2, width=0.5, pad=1.2)
    scale.outline.set_linewidth(0.5)
    fig.text((bar_left + bar_w / 2) / width, (bottom - 10.6) / height, words["score"], fontsize=ps.SIZE["note"],
             ha="center", va="bottom")


def main(lang: str = "en", out: Path | None = None) -> None:
    words = WORDS[lang]
    ps.apply(lang)
    table = m5.merged_table()
    shot = Image.open(SCREENS / "milan_map_popup.jpg")
    width = ps.TEXT_WIDTH_MM
    mm_per_px = width / (2 * MAP_WINDOW[0])                      # screenshots are printed at 800 CSS px = 170 mm
    popup = shot.crop(POPUP_CROP)
    popup_w, popup_h = popup.size[0] * mm_per_px, popup.size[1] * mm_per_px
    title, ticks = 6.0, 11.0
    row1 = max(popup_h, 80.0)
    height = title + row1 + ticks
    fig = ps.figure(width, height)

    def heading(left, top, label):
        fig.text(left / width, (top + 1.6) / height, label, fontsize=ps.SIZE["title"], fontweight="bold", ha="left",
                 va="bottom")

    def picture(image, left, bottom, w, h):
        ax = fig.add_axes([left / width, bottom / height, w / width, h / height])
        ax.imshow(image, interpolation="lanczos")
        ax.set_xticks([]), ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(ps.LIGHT)

    row1_bottom = height - title - row1
    map_left = 13.0
    map_w = width - popup_w - 5.0 - map_left
    static_map(fig, table, map_left, row1_bottom, map_w, row1, width, height, words)
    heading(0.0, height - title, words["a"].format(n=len(table)))
    picture(popup, width - popup_w, row1_bottom + row1 - popup_h, popup_w, popup_h)
    heading(width - popup_w, height - title, words["b"])
    stem = target("fig11_milan_demo", lang, out)
    ps.save(fig, stem)
    print("saved", stem.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    parser.add_argument("--capture", action="store_true", help="fetch the base map and take the screenshots again")
    arguments = parser.parse_args()
    if arguments.capture:
        capture()
    main(arguments.lang, arguments.out)
