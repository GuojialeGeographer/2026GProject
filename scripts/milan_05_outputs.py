"""Milan demo, step 5: merged table, interactive map, and the three highest / lowest photos.

    uv run python scripts/milan_05_outputs.py

Reads data/milan/ and runs the stored CV and VLM tables through pyrestore.run_task. Writes
docs/results/milan_indicators.csv, docs/milan_map.html and docs/figures/milan_highest_lowest.png.
Milan has no human ratings: the scores are a demonstration, not a validation. Runtime: seconds.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from pyrestore import plotstyle as ps
from pyrestore import run_task
from pyrestore.map import photo_map

ROOT = Path(__file__).resolve().parents[1]
MILAN, RESULTS, FIGURES = ROOT / "data" / "milan", ROOT / "docs" / "results", ROOT / "docs" / "figures"
ps.apply()
DIMS = [("Being-away", "vlm_being_away"), ("Coherence", "vlm_coherence"), ("Scope", "vlm_scope"),
        ("Fascination", "vlm_fascination")]
MEAN = "vlm_restorative_average"
CREDIT = "Photo (c) KartaView contributors, CC BY-SA 4.0; bonnet strip cut off."
COLOUR_RANGE = (0.30, 0.60)   # the 59 mean scores lie between 0.31 and 0.59


def with_attribution(indicators: pd.DataFrame) -> pd.DataFrame:
    """Add setting, source link and credit of every photo to the indicator table."""
    attribution = pd.read_csv(MILAN / "attribution.csv")
    table = indicators.merge(
        attribution[["capture_id", "photo_id", "sequence_id", "sequence_index", "setting", "park_distance_m",
                     "source_url", "credit", "licence_url"]], on="capture_id", validate="one_to_one")
    table["image_path"] = "images/kv_" + table["photo_id"].astype(str) + ".jpg"  # relative to data/milan/
    keep = (["capture_id", "photo_id", "sequence_id", "sequence_index", "captured_at", "lon", "lat", "heading",
             "setting", "park_distance_m", "image_path", "GVI", "SVF", "enclosure"]
            + [c for c in table.columns if c.startswith("seg_")]
            + [c for _, c in DIMS] + [MEAN, "vlm_model", "prompt_hash", "cv_status", "vlm_status",
                                      "source_url", "credit", "licence", "licence_url"])
    return table[keep]


def merged_table() -> pd.DataFrame:
    """Run the stored CV and VLM tables through run_task and add the attribution columns."""
    result = run_task(MILAN / "manifest.csv", ROOT / "tasks" / "prs11.yaml", ROOT / "config" / "milan.yaml",
                      cv_features=MILAN / "cv_features.csv", vlm_scores=MILAN / "vlm_scores.csv",
                      out_dir=ROOT / "outputs" / "milan", make_map=False)
    # The stored scores were made with the task file and the settings of config/milan.yaml.
    assert bool(result["provenance"].iloc[0]["precomputed_contract_match"]) is True
    return with_attribution(result["indicators"])


def top_bottom_figure(table: pd.DataFrame) -> None:
    """The three photos with the highest and the three with the lowest mean score."""
    ordered = table.sort_values([MEAN, "capture_id"], ascending=[False, True])
    picks = pd.concat([ordered.head(3), ordered.tail(3).iloc[::-1]])
    fig, axes = plt.subplots(2, 3, figsize=(ps.TEXT_WIDTH_MM / 25.4, 108 / 25.4))
    ranks = ["Highest", "2nd highest", "3rd highest", "Lowest", "2nd lowest", "3rd lowest"]
    for ax, row, rank in zip(axes.ravel(), picks.itertuples(), ranks, strict=True):
        ax.imshow(Image.open(MILAN / row.image_path).convert("RGB"))
        ax.set_axis_off()
        ax.set_title(f"{rank}: mean score {getattr(row, MEAN):.2f}", loc="left", pad=3)
        ax.text(0, -0.03, f"{row.capture_id} \u00b7 {row.setting}\nGVI {row.GVI:.2f} \u00b7 SVF {row.SVF:.2f} \u00b7 enclosure {row.enclosure:.2f}",
                transform=ax.transAxes, va="top", fontsize=ps.SIZE["note"], color=ps.GREY, linespacing=1.3)
    fig.text(0.008, 0.008, "VLM scores, not compared with human ratings.  Photos \u00a9 KartaView contributors, CC BY-SA 4.0.",
             fontsize=ps.SIZE["note"], color=ps.GREY, va="bottom")
    fig.subplots_adjust(left=0.008, right=0.992, top=0.955, bottom=0.115, wspace=0.03, hspace=0.3)
    ps.save(fig, FIGURES / "milan_highest_lowest")
    picks[["capture_id", MEAN, "setting", "GVI", "SVF", "enclosure", "source_url"]].round(4).to_csv(
        RESULTS / "milan_highest_lowest.csv", index=False)


def write_map(table: pd.DataFrame, out_html: Path, open_popup: str | None = None) -> None:
    """The interactive photo map. The colour range is set from the scores of this area."""
    park = json.loads((MILAN / "park_outline_osm.json").read_text())["elements"][0]["geometry"]
    photo_map(
        table, MEAN, out_html, image_dir=str(MILAN),
        rows=[*DIMS, ("GVI", "GVI"), ("SVF", "SVF"), ("Enclosure", "enclosure")], credit=CREDIT, link_col="source_url",
        outline=[(p["lat"], p["lon"]) for p in park],
        outline_label="Giardini pubblici Indro Montanelli (outline \u00a9 OpenStreetMap contributors)",
        legend_title="Mean VLM score", vmin=COLOUR_RANGE[0], vmax=COLOUR_RANGE[1], open_popup=open_popup,
        note_html=(f"<b>PyRestore demonstration, Milan (Porta Venezia)</b><br>{len(table)} KartaView photos, 15 June 2016, "
                   "about 50 m apart. Scores come from a vision-language model and have not been compared with human "
                   "ratings.<br>Photos \u00a9 KartaView contributors, CC BY-SA 4.0. Dashed outline: Giardini pubblici "
                   "Indro Montanelli, \u00a9 OpenStreetMap contributors."))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True), FIGURES.mkdir(parents=True, exist_ok=True)
    table = merged_table()
    table.to_csv(RESULTS / "milan_indicators.csv", index=False)
    assert COLOUR_RANGE[0] <= table[MEAN].min() and table[MEAN].max() <= COLOUR_RANGE[1]
    write_map(table, ROOT / "docs" / "milan_map.html")
    top_bottom_figure(table)
    by_setting = table.groupby("setting")[["GVI", "SVF", "enclosure", MEAN]].agg(["mean", "std", "count"]).round(3)
    by_setting.to_csv(RESULTS / "milan_summary_by_setting.csv")
    overall = table[["GVI", "SVF", "enclosure", *[c for _, c in DIMS], MEAN]].agg(["mean", "std", "min", "max"]).round(4)
    overall.to_csv(RESULTS / "milan_summary.csv")
    print(len(table), "photos")
    print(by_setting.to_string())
    print("r(mean VLM score, GVI) =", round(float(np.corrcoef(table[MEAN], table["GVI"])[0, 1]), 3))


if __name__ == "__main__":
    main()
