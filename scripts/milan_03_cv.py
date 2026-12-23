"""Milan demo, step 3 (also Figure 3): run the project's SegFormer extractor on the selected photos.

    uv run python scripts/milan_03_cv.py        (needs the cv extra)

Writes data/milan/cv_features.csv (bonnet cut off), docs/figures/fig02_segmentation_examples.png and, when the
full frames from step 2 are present, docs/results/milan_bonnet_effect.csv. Runtime: under 1 minute on Apple silicon.

    uv run python scripts/milan_03_cv.py --figure-only          # redraw Figure 3 from the stored table
    uv run python scripts/milan_03_cv.py --lang zh              # the same figure with Chinese labels

With --figure-only or --lang zh the stored data/milan/cv_features.csv is read and no table is written; only the
three photos of the figure are segmented again, and the picture is checked against the stored numbers.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_lang import add_arguments, target
from matplotlib.patches import Patch
from PIL import Image

from pyrestore import load_config, load_manifest
from pyrestore import plotstyle as ps
from pyrestore.cv import extract_cv_batch, segment_map

ROOT = Path(__file__).resolve().parents[1]
MILAN, WORK = ROOT / "data" / "milan", ROOT / "outputs" / "milan_work"
RESULTS = ROOT / "docs" / "results"
INDICATORS = ["GVI", "SVF", "enclosure"]
LABELS = {
    "en": {"highest": {"GVI": "Highest GVI", "SVF": "Highest sky share", "enclosure": "Highest enclosure"},
           "title": "{label}: {capture_id}", "values": "GVI {GVI:.3f}  sky share {SVF:.3f}  enclosure {enclosure:.3f}",
           "vegetation": "vegetation (green view index, GVI)", "sky": "sky (sky share)", "enclosure": "building, wall, fence (enclosure)",
           "credit": "Photos \u00a9 KartaView contributors, CC BY-SA 4.0; bonnet strip cut off"},
    "zh": {"highest": {"GVI": "绿视率最高", "SVF": "天空占比最高", "enclosure": "围合度最高"},
           "title": "{label}：{capture_id}", "values": "绿视率 {GVI:.3f}  天空占比 {SVF:.3f}  围合度 {enclosure:.3f}",
           "vegetation": "植被（绿视率）", "sky": "天空（天空占比）", "enclosure": "建筑、墙、栅栏（围合度）",
           "credit": "照片 \u00a9 KartaView 贡献者，CC BY-SA 4.0；已裁去车头"},
}


def overlay_figure(rows: list[tuple[str, pd.Series]], manifest: pd.DataFrame, model_id: str, target: Path,
                   lang: str = "en", tolerance: float = 1e-9) -> None:
    """Three photos (top) and the same photos with the indicator classes tinted (bottom).

    ``tolerance`` is the largest allowed gap between a class share in the picture and in the table.
    """
    words = LABELS[lang]
    # 102 mm: the line of values needs photos as wide as the column. The English legend is longer and leaves no
    # room beside it, so the credit gets a line of its own, 4 mm below.
    extra = 0.0 if lang == "zh" else 4.0
    height = 102 + extra
    fig, axes = plt.subplots(2, len(rows), figsize=(ps.TEXT_WIDTH_MM / 25.4, height / 25.4))
    for k, (label, row) in enumerate(rows):
        image_path = str(MILAN / manifest.loc[row["capture_id"], "image_path"])
        photo = np.asarray(Image.open(image_path).convert("RGB"))
        classes, id2label = segment_map(image_path, model_id)
        for class_id, name in id2label.items():  # the picture must match the numbers in the table
            assert abs(float((classes == class_id).mean()) - float(row[f"seg_{name}"])) < tolerance
        axes[0, k].imshow(photo)
        axes[1, k].imshow(ps.indicator_overlay(photo, classes, id2label))
        axes[0, k].set_title(words["title"].format(label=label, capture_id=row["capture_id"]), loc="left", pad=3)
        axes[1, k].set_title(words["values"].format(**{name: row[name] for name in INDICATORS}),
                             loc="left", pad=3, fontweight="normal", fontsize=ps.SIZE["tick"])
        axes[0, k].set_axis_off(), axes[1, k].set_axis_off()
    handles = [Patch(facecolor=ps.OVERLAY[key], label=words[key]) for key in ("vegetation", "sky", "enclosure")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, extra / height), ncol=3, handlelength=1.0,
               columnspacing=1.4, handletextpad=0.5)
    fig.text(0.995, 0.012 * 102 / height, words["credit"], fontsize=ps.SIZE["note"], color=ps.GREY, va="bottom", ha="right")
    fig.subplots_adjust(left=0.004, right=0.996, top=1 - 0.055 * 102 / height, bottom=(0.085 * 102 + extra) / height,
                        wspace=0.03, hspace=0.16)
    ps.save(fig, target)


def figure(cropped: pd.DataFrame, model_id: str, lang: str, out: Path | None, tolerance: float = 1e-9) -> dict[str, str]:
    manifest = pd.read_csv(MILAN / "manifest.csv").set_index("capture_id")
    picks = {name: cropped.loc[cropped[name].idxmax()] for name in INDICATORS}
    rows = [(LABELS[lang]["highest"][name], row) for name, row in picks.items()]
    overlay_figure(rows, manifest, model_id, target("fig02_segmentation_examples", lang, out), lang, tolerance)
    return {LABELS["en"]["highest"][name]: row["capture_id"] for name, row in picks.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    parser.add_argument("--figure-only", action="store_true", help="redraw Figure 3 from the stored cv_features.csv")
    args = parser.parse_args()
    ps.apply(args.lang)
    cfg = load_config(str(ROOT / "config" / "milan.yaml"))
    model_id = cfg["cv"]["segmenter"]
    if args.figure_only or args.lang == "zh":
        # A second run of the model can put a handful of the 1.2 million pixels in another class, so the
        # picture is compared with the stored table to 1e-5 (about 12 pixels) and not to the last digit.
        print(figure(pd.read_csv(MILAN / "cv_features.csv"), model_id, args.lang, args.out, tolerance=1e-5))
        return
    started = time.perf_counter()
    cropped = extract_cv_batch(load_manifest(MILAN / "manifest.csv"), cfg)
    seconds = time.perf_counter() - started
    assert cropped["cv_status"].eq("ok").all()
    cropped.to_csv(MILAN / "cv_features.csv", index=False)
    if not (WORK / "manifest_uncropped.csv").exists():   # the full frames exist only after milan_02 has run
        print("full frames not found: the bonnet comparison is skipped")
        uncropped = None
    else:
        uncropped = extract_cv_batch(load_manifest(WORK / "manifest_uncropped.csv"), cfg)
        assert uncropped["cv_status"].eq("ok").all()

    if uncropped is not None:
        both = cropped.merge(uncropped, on="capture_id", suffixes=("_cropped", "_uncropped"))
        effect = pd.DataFrame([
            {"indicator": name, "mean_bonnet_cut_off": both[f"{name}_cropped"].mean(), "mean_full_frame": both[f"{name}_uncropped"].mean(),
             "mean_abs_change": (both[f"{name}_cropped"] - both[f"{name}_uncropped"]).abs().mean(),
             "max_abs_change": (both[f"{name}_cropped"] - both[f"{name}_uncropped"]).abs().max(),
             "pearson_r": float(np.corrcoef(both[f"{name}_cropped"], both[f"{name}_uncropped"])[0, 1])}
            for name in ["GVI", "SVF", "enclosure", "seg_road", "seg_car"]])
        effect.round(4).to_csv(RESULTS / "milan_bonnet_effect.csv", index=False)

    picks = figure(cropped, model_id, args.lang, args.out)
    summary = cropped[["GVI", "SVF", "enclosure"]].describe().loc[["mean", "std", "min", "max"]].round(3)
    print(f"{len(cropped)} photos, {seconds:.1f} s for the cropped set ({seconds / len(cropped):.2f} s per photo incl. model load)")
    print(summary.to_string())
    if uncropped is not None:
        print(effect.round(4).to_string(index=False))
    print(picks)


if __name__ == "__main__":
    main()
