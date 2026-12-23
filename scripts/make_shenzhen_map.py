"""Figure 13: the VLM score and the human rating at the same 465 Shenzhen locations.

    uv run python scripts/make_shenzhen_map.py
    uv run python scripts/make_shenzhen_map.py --figure-only     # redraw from the stored Moran table
    uv run python scripts/make_shenzhen_map.py --lang zh         # Chinese labels, stored table only

Two maps side by side with one colour scale, a scale bar, a north arrow and the projection.
Also writes docs/results/shenzhen_moran.csv with the global Moran's I of both variables
(8 nearest neighbours, 999 permutations), computed with pyrestore.map.local_moran. With
--figure-only or --lang zh that table is read, not computed and not written.

The English run also writes the interactive map docs/shenzhen_map.html with pyrestore.map.make_map: the
same 465 points coloured by the VLM score, with the VLM score and the human rating in the pop-up. The
street-view photos may not be redistributed, so the pop-ups show no photo. With --out the map goes to
that folder, like the figure.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from figure_lang import add_arguments, target
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from pyproj import Transformer

from pyrestore import plotstyle as ps
from pyrestore.map import local_moran, make_map

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shenzhen"
TABLES = ROOT / "docs" / "results"
CRS = "EPSG:32650"   # WGS 84 / UTM zone 50N, metres
BASE = 17.5           # bottom edge of the maps in mm
PANELS = [("vlm_restorative_average", "a", "VLM score, mean of the four dimensions"),
          ("Average", "b", "Human rating, mean of the four dimensions")]
WORDS = {
    "en": {"vlm_restorative_average": PANELS[0][2], "Average": PANELS[1][2], "title": "{letter}   {label}",
           "stats": "mean {mean:.3f}   SD {sd:.3f}   Moran's I {moran:.2f}", "north": "N",
           "scale": "Score, same scale in both maps"},
    "zh": {"vlm_restorative_average": "VLM 评分，四维均值", "Average": "人工评分，四维均值", "title": "{letter}　{label}",
           "stats": "均值 {mean:.3f}　标准差 {sd:.3f}　莫兰指数 {moran:.2f}", "north": "北",
           "scale": "评分，两图色标相同"},
}


def load() -> gpd.GeoDataFrame:
    table = (pd.read_csv(DATA / "manifest.csv")[["capture_id", "lon", "lat"]]
             .merge(pd.read_csv(DATA / "vlm_scores.csv")[["capture_id", "vlm_restorative_average"]], on="capture_id",
                    validate="one_to_one")
             .merge(pd.read_csv(DATA / "reference.csv")[["capture_id", "Average"]], on="capture_id",
                    validate="one_to_one"))
    return gpd.GeoDataFrame(table, geometry=gpd.points_from_xy(table["lon"], table["lat"]), crs="EPSG:4326")


def moran_table(points: gpd.GeoDataFrame) -> pd.DataFrame:
    rows = []
    for column, _, label in PANELS:
        _, value, p_value = local_moran(points, column, k=8, seed=42)
        rows.append({"variable": column, "label": label, "n": len(points), "k_neighbours": 8, "permutations": 999,
                     "global_moran_i": value, "pseudo_p": p_value, "mean": points[column].mean(),
                     "sd": points[column].std()})
    return pd.DataFrame(rows)


def interactive_map(points: gpd.GeoDataFrame, out_html: Path) -> None:
    """The 465 points on an interactive map, coloured by the VLM score; a click shows both scores of the point."""
    make_map(points, PANELS[0][0], str(out_html), candidate_col="none",
             boundary=gpd.read_file(ROOT / "assets" / "boundaries" / "shenzhen_districts.gpkg"),
             boundary_name="District boundaries (DataV.GeoAtlas)", legend_title="VLM score, mean of four",
             rows=[("Human rating, mean of four", PANELS[1][0])],
             note_html=(f"<b>PyRestore validation case, Shenzhen</b><br>{len(points)} street-view positions with the mean "
                        "of the four VLM scores and the mean of the four dimensions of the human ratings (Ma and Kwan, "
                        "2026). The street-view photos may not be redistributed, so the pop-ups show no photo."))
    print("saved", out_html.name)


def main(argv: list[str] | None = None) -> None:
    """``argv`` lets a notebook call the script, e.g. ``main(["--out", folder])``; None reads the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    parser.add_argument("--figure-only", action="store_true", help="redraw the figure from the stored Moran table")
    args = parser.parse_args(argv)
    words = WORDS[args.lang]
    ps.apply(args.lang)
    points = load()
    if args.figure_only or args.lang == "zh":
        moran = pd.read_csv(TABLES / "shenzhen_moran.csv")
    else:
        moran = moran_table(points)
        TABLES.mkdir(parents=True, exist_ok=True)
        moran.round(4).to_csv(TABLES / "shenzhen_moran.csv", index=False)
    print(moran.round(3).to_string(index=False))

    districts = gpd.read_file(ROOT / "assets" / "boundaries" / "shenzhen_districts.gpkg").to_crs(CRS)
    projected = points.to_crs(CRS).sample(frac=1.0, random_state=0)   # mixed drawing order
    west, south, east, north = districts.total_bounds
    pad = 1500.0
    west, south, east, north = west - pad, south - pad, east + pad, north + pad
    aspect = (north - south) / (east - west)

    width, gap, left = ps.TEXT_WIDTH_MM, 3.0, 10.0
    panel_w = (width - left - gap - 0.6) / 2
    panel_h = panel_w * aspect
    height = panel_h + 26.5
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    lon_ticks, lat_ticks = [113.8, 114.0, 114.2, 114.4], [22.5, 22.6, 22.7, 22.8]
    mid_lat, mid_lon = 22.63, 114.19
    fig = ps.figure(width, height)
    norm = Normalize(0.0, 1.0)
    for k, (column, letter, _) in enumerate(PANELS):
        x = left + k * (panel_w + gap)
        ax = fig.add_axes([x / width, BASE / height, panel_w / width, panel_h / height])
        districts.plot(ax=ax, facecolor="#efefef", edgecolor="#9a9a9a", linewidth=0.5, zorder=1)
        ax.scatter(projected.geometry.x, projected.geometry.y, c=projected[column], cmap=ps.SEQUENTIAL, norm=norm,
                   s=9, edgecolor="white", linewidths=0.3, zorder=3)
        ax.set_xlim(west, east), ax.set_ylim(south, north)
        ax.set_aspect("equal")
        # longitude and latitude on the frame (positions taken at the middle of the map)
        ax.set_xticks([to_utm.transform(lon, mid_lat)[0] for lon in lon_ticks])
        ax.set_xticklabels([f"{lon:.1f}\u00b0E" for lon in lon_ticks], fontsize=ps.SIZE["note"])
        ax.set_yticks([to_utm.transform(mid_lon, lat)[1] for lat in lat_ticks])
        ax.set_yticklabels([f"{lat:.1f}\u00b0N" for lat in lat_ticks] if k == 0 else [], fontsize=ps.SIZE["note"])
        ax.tick_params(length=2, width=0.5, pad=1.5)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(ps.GREY)
        row = moran[moran["variable"] == column].iloc[0]
        fig.text(x / width, (BASE + panel_h + 5.4) / height, words["title"].format(letter=letter, label=words[column]),
                 fontsize=ps.SIZE["title"], fontweight="bold", ha="left", va="bottom")
        fig.text(x / width, (BASE + panel_h + 1.4) / height,
                 words["stats"].format(mean=row["mean"], sd=row["sd"], moran=row["global_moran_i"]),
                 fontsize=ps.SIZE["tick"], color=ps.GREY, ha="left", va="bottom")
        # scale bar, 20 km
        bar_x, bar_y = west + 3000, south + 3200
        ax.add_patch(Rectangle((bar_x, bar_y), 10000, 700, facecolor=ps.INK, edgecolor=ps.INK, linewidth=0.5, zorder=5))
        ax.add_patch(Rectangle((bar_x + 10000, bar_y), 10000, 700, facecolor="white", edgecolor=ps.INK,
                               linewidth=0.5, zorder=5))
        for offset, tick in ((0, "0"), (10000, "10"), (20000, "20 km")):
            ax.text(bar_x + offset, bar_y + 1500, tick, ha="center" if offset < 20000 else "left", va="bottom",
                    fontsize=ps.SIZE["note"], zorder=5)
        # north arrow (grid north of the projection; the meridian convergence here is below 1.2 degrees)
        nx, ny = east - 4500, north - 9500
        ax.annotate("", xy=(nx, ny + 6000), xytext=(nx, ny), zorder=5,
                    arrowprops={"arrowstyle": "-|>", "color": ps.INK, "linewidth": 1.0, "mutation_scale": 8})
        ax.text(nx, ny - 600, words["north"], ha="center", va="top", fontsize=ps.SIZE["tick"], fontweight="bold", zorder=5)

    cax = fig.add_axes([70.0 / width, 5.5 / height, 60.0 / width, 2.6 / height])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=ps.SEQUENTIAL), cax=cax, orientation="horizontal")
    bar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    bar.set_ticklabels(["0", "0.25", "0.5", "0.75", "1"])
    bar.outline.set_linewidth(0.5)
    fig.text(68.0 / width, 6.8 / height, words["scale"], fontsize=ps.SIZE["tick"], ha="right", va="center")
    stem = target("fig10_shenzhen_maps", args.lang, args.out)
    ps.save(fig, stem)
    plt.close("all")
    print("saved", stem.name)
    if args.lang == "en":
        interactive_map(points, (args.out or ROOT / "docs") / "shenzhen_map.html")


if __name__ == "__main__":
    main()
