"""Shenzhen (465 captures): Tables 9 to 12 and Figures 12 and 14 of the report.

    OMP_NUM_THREADS=1 uv run python scripts/shenzhen_tables.py

Inputs are the tables in data/shenzhen/ (CV values from the source table, the 465 stored VLM
scores, the human PRS-11 ratings, and the stored scores that a VLM gave to the image descriptions
with and without prior knowledge in the prompt, see scripts/shenzhen_text_prior.py). Nothing is
scored again and no request is sent. Results go to docs/results/ and docs/figures/.
Runtime: about 15 minutes (the random forest takes nearly all of it).
Add --figures-only to redraw the two figures from the saved tables in a few seconds.

    uv run python scripts/shenzhen_tables.py --lang zh                         # Chinese labels, saved tables only
    uv run python scripts/shenzhen_tables.py --figures-only                    # both figures again, English

The functions and files keep the numbers of an earlier draft: table6, table7 and table8 give Tables 9, 10 and 11-12,
figure7 gives Figure 12 (fig08_vlm_vs_human) and figure8 gives Figure 14 (fig09_model_comparison). Figure 14 draws
the sets that look at the photo and the sets that read a description as two panels and compares only within a panel.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from figure_lang import add_arguments, target
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pyrestore import plotstyle as ps
from pyrestore.benchmark import (
    PRIOR_COLUMN,
    compare,
    cosine_similarity,
    longitude_blocks,
    near_block_boundary,
    spatial_cells,
)
from pyrestore.benchmark import cell_bootstrap as benchmark_cell_bootstrap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shenzhen"
TABLES = ROOT / "docs" / "results"
TABLES.mkdir(parents=True, exist_ok=True)

CV3 = ["GVI", "SVF", "enclosure"]
CV7 = CV3 + ["Canny_Edges", "Hue_Mean", "Saturation_Mean", "Lightness_Mean"]
VLM4 = ["vlm_being_away", "vlm_coherence", "vlm_scope", "vlm_fascination"]
PAIRS = [
    ("Being-away", "vlm_being_away", "Being-away"),
    ("Coherence", "vlm_coherence", "Coherence"),
    ("Scope", "vlm_scope", "Scope"),
    ("Fascination", "vlm_fascination", "Fascination"),
    ("Mean of four", "vlm_restorative_average", "Average"),
]
DIMENSIONS = ["being_away", "coherence", "scope", "fascination"]
# A VLM read the published text description of an image instead of the image (scripts/shenzhen_text_prior.py).
TEXT4 = [f"text_{name}" for name in DIMENSIONS]                          # description only
# ... and the prompt also held the descriptions and ratings of the 10 most similar rated images. These
# scores exist once for every held-out block; "{block}" picks the columns made without ratings of that block.
TEXTPRIOR4 = [f"textprior_h{{block}}_{name}" for name in DIMENSIONS]
FEATURE_SETS = {"CV (3)": CV3, "VLM (4)": VLM4, "CV + VLM (7)": CV3 + VLM4,
                "Prior (1)": [PRIOR_COLUMN], "VLM + prior (5)": VLM4 + [PRIOR_COLUMN],
                "Text (4)": TEXT4, "Text, prior in prompt (4)": TEXTPRIOR4,
                "Text, prior in prompt + VLM (8)": TEXTPRIOR4 + VLM4}
SEEDS = (42, 0, 1, 2, 3)
N_BOOT, CELL_DEG = 2000, 0.05

ps.apply()


def load() -> pd.DataFrame:
    manifest = pd.read_csv(DATA / "manifest.csv")[["capture_id", "lon", "lat"]]
    table = (manifest.merge(pd.read_csv(DATA / "cv_features.csv"), on="capture_id", validate="one_to_one")
             .merge(pd.read_csv(DATA / "vlm_scores.csv"), on="capture_id", validate="one_to_one")
             .merge(pd.read_csv(DATA / "reference.csv"), on="capture_id", validate="one_to_one"))
    assert len(table) == 465 and table["vlm_status"].eq("ok").all()
    assert set(table["prompt_hash"]) == {"35128c8cfbadece8"}
    table = table.merge(text_scores(), on="capture_id", validate="one_to_one")
    # Coarse spatial cells (about 5 km) used only to resample whole neighbourhoods together.
    table["cell"] = spatial_cells(table["lon"], table["lat"], CELL_DEG)
    return table


def text_scores() -> pd.DataFrame:
    """The stored scores of the image descriptions, one row per image.

    ``text_*``: no prior knowledge. ``textprior_h{h}_*``: prior knowledge of 10 similar images in the
    prompt, searched outside the block of the image and outside block h. ``*_mean``: mean of the four
    scores when only the own block is left out, for 5, 10 and 20 similar images.
    """
    stored = pd.read_csv(DATA / "vlm_scores_from_descriptions.csv")
    assert stored.groupby("capture_id").size().eq(8).all()
    without = stored[stored["setting"] == "no_prior"].set_index("capture_id")[DIMENSIONS].add_prefix("text_")
    with_prior = stored[(stored["setting"] == "prior") & (stored["k"] == 10)]
    wide = with_prior.pivot(index="capture_id", columns="held_out_block", values=DIMENSIONS)
    wide.columns = [f"textprior_h{held}_{name}" for name, held in wide.columns]
    out = without.join(wide)
    out["text_mean"] = without.mean(axis=1)
    own = stored[(stored["setting"] == "prior") & (stored["held_out_block"] == stored["block"])]
    for k, rows in own.groupby("k"):
        out[f"textprior_k{k}_mean"] = rows.set_index("capture_id")[DIMENSIONS].mean(axis=1)
    assert len(out) == 465 and not out.isna().any().any()
    return out.reset_index()


def similarity_matrix(table: pd.DataFrame) -> np.ndarray:
    """Cosine similarity of the published CLIP image vectors, in the row order of the table."""
    stored = np.load(DATA / "clip_image_vectors.npz", allow_pickle=False)
    order = pd.Series(np.arange(len(stored["capture_id"])), index=stored["capture_id"])
    return cosine_similarity(stored["vector"][order.loc[table["capture_id"]].to_numpy()])


def cell_bootstrap(table: pd.DataFrame, statistic) -> np.ndarray:
    """Resample whole spatial cells with replacement and recompute a statistic."""
    return benchmark_cell_bootstrap(table["cell"], statistic, n_boot=N_BOOT)


def corr_row(table: pd.DataFrame, x: str, y: str) -> dict[str, float]:
    result = pearsonr(table[x], table[y])
    fisher = result.confidence_interval(0.95)
    xv, yv = table[x].to_numpy(), table[y].to_numpy()
    boot = cell_bootstrap(table, lambda idx: np.corrcoef(xv[idx], yv[idx])[0, 1])
    return {"r": result.statistic, "ci95_iid_low": fisher.low, "ci95_iid_high": fisher.high,
            "ci95_cell_low": np.percentile(boot, 2.5), "ci95_cell_high": np.percentile(boot, 97.5)}


def table6(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in CV3:
        rows.append({"indicator": name, "n": len(table), "mean": table[name].mean(), "sd": table[name].std(),
                     "min": table[name].min(), "max": table[name].max(), **corr_row(table, name, "Average")})
    return pd.DataFrame(rows)


def table7(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, vlm, human in PAIRS:
        v, h = table[vlm], table[human]
        rows.append({
            "dimension": label, "n": len(table), **corr_row(table, vlm, human),
            "spearman_rho": spearmanr(v, h).statistic,
            "vlm_mean": v.mean(), "vlm_sd": v.std(), "vlm_min": v.min(), "vlm_max": v.max(),
            "human_mean": h.mean(), "human_sd": h.std(), "human_min": h.min(), "human_max": h.max(),
            "mean_difference_vlm_minus_human": (v - h).mean(), "sd_ratio_vlm_over_human": v.std() / h.std(),
        })
    return pd.DataFrame(rows)


def table8(table: pd.DataFrame, seeds: tuple[int, ...] = SEEDS):
    """Out-of-block scores of every feature set and model, with intervals and paired differences.

    The forest is fitted once per seed; the first seed gives the reported row.
    """
    blocks = longitude_blocks(table["lon"], 5)
    stored_blocks = pd.read_csv(DATA / "vlm_scores_from_descriptions.csv").drop_duplicates("capture_id")
    assert (stored_blocks.set_index("capture_id")["block"].loc[table["capture_id"]].to_numpy() == blocks).all()
    similarity = similarity_matrix(table)
    scores, settings, predictions = compare(table, "Average", FEATURE_SETS, blocks, seeds=seeds, n_jobs=4,
                                            similarity=similarity)
    y = table["Average"].to_numpy()

    def boot_r2(predicted):
        return cell_bootstrap(table, lambda idx: r2_score(y[idx], predicted[idx]))

    main = scores[(scores["model"] != "forest") | (scores["seed"] == seeds[0])].copy()
    lows, highs = [], []
    for row in main.itertuples():
        boot = boot_r2(predictions[(row.feature_set, row.model, row.seed)])
        lows.append(np.percentile(boot, 2.5)), highs.append(np.percentile(boot, 97.5))
    main["r2_ci95_cell_low"], main["r2_ci95_cell_high"] = lows, highs
    forest = scores[scores["model"] == "forest"].groupby("feature_set")["r2"].agg(["mean", "min", "max"])
    main["r2_forest_seed_mean"] = main.apply(
        lambda r: forest.loc[r.feature_set, "mean"] if r.model == "forest" else np.nan, axis=1)
    main["r2_forest_seed_min"] = main.apply(
        lambda r: forest.loc[r.feature_set, "min"] if r.model == "forest" else np.nan, axis=1)
    main["r2_forest_seed_max"] = main.apply(
        lambda r: forest.loc[r.feature_set, "max"] if r.model == "forest" else np.nan, axis=1)

    # Paired differences in pooled R2, resampling the same cells for both models.
    def diff(a, b):
        pa, pb = predictions[a], predictions[b]
        boot = cell_bootstrap(table, lambda idx: r2_score(y[idx], pa[idx]) - r2_score(y[idx], pb[idx]))
        return {"a": " / ".join(map(str, a[:2])), "b": " / ".join(map(str, b[:2])),
                "r2_a_minus_b": r2_score(y, pa) - r2_score(y, pb),
                "ci95_cell_low": np.percentile(boot, 2.5), "ci95_cell_high": np.percentile(boot, 97.5),
                "share_of_resamples_above_zero": float((boot > 0).mean())}

    s = seeds[0]
    comparisons = pd.DataFrame([
        diff(("VLM (4)", "ridge", -1), ("CV (3)", "ridge", -1)),
        diff(("CV + VLM (7)", "ridge", -1), ("VLM (4)", "ridge", -1)),
        diff(("CV + VLM (7)", "ridge", -1), ("CV (3)", "ridge", -1)),
        diff(("VLM (4)", "forest", s), ("CV (3)", "forest", s)),
        diff(("CV + VLM (7)", "forest", s), ("VLM (4)", "forest", s)),
        diff(("CV + VLM (7)", "forest", s), ("CV (3)", "forest", s)),
        diff(("CV + VLM (7)", "ridge", -1), ("CV + VLM (7)", "forest", s)),
        diff(("CV + VLM (7)", "ridge", -1), ("none", "mean", -1)),
        diff(("VLM + prior (5)", "ridge", -1), ("VLM (4)", "ridge", -1)),
        diff(("VLM + prior (5)", "ridge", -1), ("Prior (1)", "ridge", -1)),
        diff(("Prior (1)", "ridge", -1), ("VLM (4)", "ridge", -1)),
        diff(("VLM + prior (5)", "forest", s), ("VLM (4)", "forest", s)),
        diff(("VLM + prior (5)", "forest", s), ("Prior (1)", "forest", s)),
        diff(("VLM + prior (5)", "ridge", -1), ("VLM + prior (5)", "forest", s)),
        # prior knowledge in the prompt (descriptions in place of images)
        diff(("Text, prior in prompt (4)", "ridge", -1), ("Text (4)", "ridge", -1)),
        diff(("Text, prior in prompt (4)", "ridge", -1), ("VLM + prior (5)", "ridge", -1)),
        diff(("Text, prior in prompt (4)", "ridge", -1), ("VLM (4)", "ridge", -1)),
        diff(("Text, prior in prompt + VLM (8)", "ridge", -1), ("Text, prior in prompt (4)", "ridge", -1)),
        diff(("Text, prior in prompt + VLM (8)", "ridge", -1), ("VLM + prior (5)", "ridge", -1)),
        diff(("Text (4)", "ridge", -1), ("VLM (4)", "ridge", -1)),
        diff(("Text, prior in prompt (4)", "forest", s), ("Text (4)", "forest", s)),
        diff(("Text, prior in prompt (4)", "forest", s), ("VLM + prior (5)", "forest", s)),
        diff(("Text, prior in prompt + VLM (8)", "forest", s), ("Text, prior in prompt (4)", "forest", s)),
        diff(("Text, prior in prompt (4)", "ridge", -1), ("Text, prior in prompt (4)", "forest", s)),
    ])
    return main, scores, settings, comparisons, blocks, predictions


def text_prior_correlations(table: pd.DataFrame) -> pd.DataFrame:
    """Mean of the four description scores against the human mean, with no model fitted in between.

    One row without prior knowledge and one for 5, 10 and 20 similar images in the prompt; the block
    of the image is always left out of the search.
    """
    rows = [{"setting": "no_prior", "similar_images_k": 0, "n": len(table), **corr_row(table, "text_mean", "Average")}]
    for k in (5, 10, 20):
        rows.append({"setting": "prior", "similar_images_k": k, "n": len(table),
                     **corr_row(table, f"textprior_k{k}_mean", "Average")})
    return pd.DataFrame(rows)


def boundary_buffer_check(table: pd.DataFrame, km: float = 1.0) -> pd.DataFrame:
    """Ridge again, with images closer than ``km`` to a block boundary neither fitted on nor used as similar places.

    All 465 images are still predicted. This shows whether look-alikes just across a block boundary
    carry the result.
    """
    blocks = longitude_blocks(table["lon"], 5)
    near = near_block_boundary(table["lon"], table["lat"], blocks, km)
    sets = {name: FEATURE_SETS[name] for name in ("VLM (4)", "Prior (1)", "VLM + prior (5)")}
    kept, _, _ = compare(table, "Average", sets, blocks, models=("ridge",), similarity=similarity_matrix(table),
                         train_mask=~near)
    full, _, _ = compare(table, "Average", sets, blocks, models=("ridge",), similarity=similarity_matrix(table))
    out = kept[kept["model"] == "ridge"][["feature_set", "r2", "rmse"]].rename(
        columns={"r2": "r2_with_buffer", "rmse": "rmse_with_buffer"})
    out = out.merge(full[full["model"] == "ridge"][["feature_set", "r2"]].rename(columns={"r2": "r2_all_images"}),
                    on="feature_set")
    out.insert(1, "buffer_km", km)
    out.insert(2, "images_left_out_of_training", int(near.sum()))
    return out


def ridgecv_check(table: pd.DataFrame) -> pd.DataFrame:
    """A second, simpler run: one RidgeCV per fold, also with all seven CV descriptors.

    The seven descriptors are the three indicators plus mean hue, saturation, lightness and the
    Canny edge share.
    """
    blocks = pd.qcut(table["lon"], 5, labels=False)
    y = table["Average"].to_numpy()
    rows = []
    for name, cols in [("CV (3)", CV3), ("CV (7 descriptors)", CV7), ("VLM (4)", VLM4),
                       ("CV7 + VLM4 (11)", CV7 + VLM4), ("CV3 + VLM4 (7)", CV3 + VLM4)]:
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
        predicted = cross_val_predict(model, table[cols].to_numpy(), y, groups=blocks, cv=LeaveOneGroupOut())
        rows.append({"feature_set": name, "n_features": len(cols), "r2_ridgecv": r2_score(y, predicted)})
    return pd.DataFrame(rows)


H7 = 131.0   # height of the scatter figure in mm
SCATTER_WORDS = {
    "en": {"Mean of four": "Mean of four", "Being-away": "Being away", "Coherence": "Coherence", "Scope": "Scope",
           "Fascination": "Fascination", "human": "Human rating", "vlm": "VLM score", "fit": "fit",
           "one": "one photo", "least": "least-squares fit", "sd": "mean \u00b1 1 SD"},
    "zh": {"Mean of four": "四维均值", "Being-away": "远离日常", "Coherence": "连贯性", "Scope": "延展性",
           "Fascination": "吸引力", "human": "人工评分", "vlm": "VLM 评分", "fit": "拟合",
           "one": "一张照片", "least": "最小二乘拟合", "sd": "均值 \u00b1 1 个标准差"},
}


def figure7(table: pd.DataFrame, t7: pd.DataFrame, lang: str = "en", out: Path | None = None) -> None:
    """VLM score against human rating: the mean first, then the four dimensions, on equal square axes."""
    words = SCATTER_WORDS[lang]
    fig = ps.figure(ps.TEXT_WIDTH_MM, H7)
    order = [PAIRS[4], PAIRS[0], PAIRS[1], PAIRS[2], PAIRS[3]]
    size, x0, y_top, gap_x, gap_y = 42.0, 14.0, H7 - 11.0, 13.0, 24.0
    for k, (label, vlm, human) in enumerate(order):
        row, col = divmod(k, 3)
        left, bottom = x0 + col * (size + gap_x), y_top - size - row * (size + gap_y)
        ax = fig.add_axes([left / ps.TEXT_WIDTH_MM, bottom / H7, size / ps.TEXT_WIDTH_MM, size / H7])
        stats = t7[t7["dimension"] == label].iloc[0]
        x, y = table[human].to_numpy(), table[vlm].to_numpy()
        ax.plot([0, 1], [0, 1], color=ps.LIGHT, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.scatter(x, y, s=7, color=ps.BLUE, alpha=0.25, linewidths=0, zorder=2)
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, intercept + slope * xs, color=ps.VERMILLION, linewidth=ps.LINE["data"], zorder=3)
        ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1), yerr=y.std(ddof=1), fmt="o", color=ps.INK,
                    markersize=3.2, elinewidth=1.0, capsize=2.2, capthick=1.0, zorder=4)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1]), ax.set_yticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"]), ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_aspect("equal")
        ax.set_title(words[label], pad=18)
        ax.text(0.5, 1.035, f"r = {stats['r']:.2f}  [{stats['ci95_cell_low']:.2f}, {stats['ci95_cell_high']:.2f}]",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=ps.SIZE["tick"], color=ps.GREY)
        ax.set_xlabel(words["human"])
        if col == 0:
            ax.set_ylabel(words["vlm"])
        if k == 0:   # the two reference lines are named where they are
            ax.text(0.985, 0.90, "y = x", ha="right", va="top", fontsize=ps.SIZE["note"], color=ps.GREY, rotation=45,
                    rotation_mode="anchor")
            ax.text(0.845, intercept + slope * 0.845 + 0.03, words["fit"], ha="center", va="bottom", fontsize=ps.SIZE["note"],
                    color=ps.VERMILLION)
    # last cell: what the marks mean
    left, bottom = x0 + 2 * (size + gap_x), y_top - size - (size + gap_y)
    ax = fig.add_axes([left / ps.TEXT_WIDTH_MM, bottom / H7, size / ps.TEXT_WIDTH_MM, size / H7])
    ax.axis("off")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.scatter([0.06], [0.86], s=14, color=ps.BLUE, alpha=0.45, linewidths=0)
    ax.text(0.16, 0.86, words["one"], va="center", fontsize=ps.SIZE["tick"])
    ax.plot([0.0, 0.12], [0.70, 0.70], color=ps.VERMILLION, linewidth=ps.LINE["data"])
    ax.text(0.16, 0.70, words["least"], va="center", fontsize=ps.SIZE["tick"])
    ax.plot([0.0, 0.12], [0.54, 0.54], color=ps.LIGHT, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(0.16, 0.54, "y = x", va="center", fontsize=ps.SIZE["tick"])
    ax.errorbar([0.06], [0.38], xerr=[0.055], yerr=[0.055], fmt="o", color=ps.INK, markersize=3.2, elinewidth=1.0,
                capsize=2.2, capthick=1.0)
    ax.text(0.16, 0.38, words["sd"], va="center", fontsize=ps.SIZE["tick"])
    ps.save(fig, target("fig08_vlm_vs_human", lang, out))


def _minus(text: str) -> str:
    return text.replace("-", "\u2212")


# Figure 14 in two panels: (key, [(feature set, label)], [(a, b, label of a - b)]). A panel holds the feature sets
# of one kind of input, and differences are taken only between two sets of the same panel.
SPLIT_PANELS = [
    ("image", [("CV (3)", "cv"), ("VLM (4)", "vlm"), ("CV + VLM (7)", "cv_vlm"), ("Prior (1)", "prior"),
               ("VLM + prior (5)", "vlm_prior")],
     [("VLM (4)", "CV (3)", "d_vlm_cv"), ("CV + VLM (7)", "VLM (4)", "d_both_vlm"),
      ("VLM + prior (5)", "VLM (4)", "d_prior_vlm"), ("VLM + prior (5)", "Prior (1)", "d_prior_alone")]),
    ("text", [("Text (4)", "text"), ("Text, prior in prompt (4)", "text_prior"),
              ("Text, prior in prompt + VLM (8)", "text_prior_vlm")],
     [("Text, prior in prompt (4)", "Text (4)", "d_text_prior"),
      ("Text, prior in prompt + VLM (8)", "Text, prior in prompt (4)", "d_text_vlm")]),
]
SPLIT_WORDS = {
    "en": {"image_title": "a   From the photo: predicting the human rating, ridge regression",
           "text_title": "b   From a description: predicting the human rating, ridge regression",
           "cv": "Visual indicators (3)", "vlm": "VLM scores (4)", "cv_vlm": "Visual indicators + VLM scores (7)",
           "prior": "Prior rating (1)", "vlm_prior": "VLM scores + prior rating (5)",
           "d_vlm_cv": "VLM scores \u2212 visual indicators", "d_both_vlm": "(Visual indicators + VLM scores) \u2212 VLM scores",
           "d_prior_vlm": "(VLM scores + prior rating) \u2212 VLM scores",
           "d_prior_alone": "(VLM scores + prior rating) \u2212 prior rating",
           "text": "Description scores, no prior (4)", "text_prior": "Description scores, prior in prompt (4)",
           "text_prior_vlm": "Description scores, prior in prompt + VLM scores (8)",
           "d_text_prior": "Prior in prompt \u2212 no prior", "d_text_vlm": "(Prior in prompt + VLM scores) \u2212 prior in prompt",
           "r2": "Out-of-block R\u00b2", "difference": "Difference in R\u00b2", "mean": "training mean",
           "values": "R\u00b2  [95% interval]"},
    "zh": {"image_title": "a　看图：预测人工评分，岭回归", "text_title": "b　读描述：预测人工评分，岭回归",
           "cv": "视觉指标（3）", "vlm": "VLM 评分（4）", "cv_vlm": "视觉指标 + VLM 评分（7）",
           "prior": "先验评分（1）", "vlm_prior": "VLM 评分 + 先验评分（5）",
           "d_vlm_cv": "VLM 评分 \u2212 视觉指标", "d_both_vlm": "（视觉指标 + VLM 评分）\u2212 VLM 评分",
           "d_prior_vlm": "（VLM 评分 + 先验评分）\u2212 VLM 评分",
           "d_prior_alone": "（VLM 评分 + 先验评分）\u2212 先验评分",
           "text": "描述评分，不带先验（4）", "text_prior": "描述评分，提示词带先验（4）",
           "text_prior_vlm": "描述评分，提示词带先验 + VLM 评分（8）",
           "d_text_prior": "提示词带先验 \u2212 不带先验", "d_text_vlm": "（提示词带先验 + VLM 评分）\u2212 提示词带先验",
           "r2": "留出城区块的 R\u00b2", "difference": "R\u00b2 之差", "mean": "训练块均值",
           "values": "R\u00b2  [95% 区间]"},
}


def figure8(main: pd.DataFrame, differences: pd.DataFrame, lang: str = "en", out: Path | None = None) -> None:
    """Figure 14 in two panels, ridge regression only: (a) feature sets that look at the image, (b) feature sets for
    which the VLM read a description. In each panel the upper plot is the out-of-block R2 (dot: all held-out
    images; line: 95% interval; grey ticks: the five blocks) and the lower plot the differences inside the panel.
    All numbers are read from the two saved tables."""
    words = SPLIT_WORDS[lang]
    width, row_mm, label_mm, plot_mm = ps.TEXT_WIDTH_MM, 5.0, 71.0, 62.0
    title_mm, axis_mm, between_mm = 8.0, 11.0, 5.0          # panel title; tick labels and axis label; gap between panels
    height = sum(title_mm + (len(rows) + 1) * row_mm + axis_mm + len(pairs) * row_mm + axis_mm
                 for _, rows, pairs in SPLIT_PANELS) + between_mm * (len(SPLIT_PANELS) - 1)
    fig = ps.figure(width, height)
    ridge = main[main["model"] == "ridge"].set_index("feature_set")
    base = main[main["model"] == "mean"].iloc[0]["r2"]
    ticks_at = [-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5]
    tick_text = ["\u22120.1", "0", "0.1", "0.2", "0.3", "0.4", "0.5"]

    def axes(top: float, n_rows: int):
        """Axes whose upper edge is ``top`` mm below the top of the figure."""
        return fig.add_axes([label_mm / width, 1 - (top + n_rows * row_mm) / height, plot_mm / width,
                             n_rows * row_mm / height])

    def finish(ax, labels: list[str], n_rows: int, xlabel: str) -> None:
        ax.set_yticks(range(len(labels) - 1, -1, -1)), ax.set_yticklabels(labels, color=ps.INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-0.6, n_rows - 0.6), ax.set_xlim(-0.15, 0.50)
        ax.set_xticks(ticks_at), ax.set_xticklabels(tick_text)
        ax.set_xlabel(xlabel)

    top = 0.0
    for key, rows, pairs in SPLIT_PANELS:
        fig.text(2 / width, 1 - (top + 3.6) / height, words[f"{key}_title"], ha="left",
                 va="center", fontsize=ps.SIZE["title"], fontweight="bold")
        top += title_mm
        n = len(rows)
        ax = axes(top, n + 1)                               # one extra row at the top for the two captions
        ax.axvline(0, color=ps.LIGHT, linewidth=0.6, zorder=1)
        ax.axvline(base, color=ps.GREY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        for k, (name, _) in enumerate(rows):
            row, y = ridge.loc[name], n - 1 - k
            ax.scatter([row[f"r2_block{b}"] for b in range(1, 6)], np.full(5, y) + 0.3, s=9, marker="|", color=ps.LIGHT,
                       linewidths=1.0, zorder=2)
            ax.plot([row["r2_ci95_cell_low"], row["r2_ci95_cell_high"]], [y, y], color=ps.INK, linewidth=ps.LINE["data"],
                    zorder=3)
            ax.scatter([row["r2"]], [y], s=22, color=ps.INK, zorder=4)
            value = f"{row['r2']:.3f}  [{row['r2_ci95_cell_low']:.3f}, {row['r2_ci95_cell_high']:.3f}]"
            ax.text(1.03, y, _minus(value), transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=ps.SIZE["tick"])
        ax.text(base - 0.008, n - 0.05, words["mean"], ha="right", va="center", fontsize=ps.SIZE["note"], color=ps.GREY)
        ax.text(1.03, n - 0.05, words["values"], transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=ps.SIZE["tick"], color=ps.GREY)
        finish(ax, [words[label] for _, label in rows], n + 1, words["r2"])
        top += (n + 1) * row_mm + axis_mm

        bx = axes(top, len(pairs))
        bx.axvline(0, color=ps.GREY, linewidth=0.8, zorder=1)
        for k, (a, b, _) in enumerate(pairs):
            row = differences[(differences["a"] == f"{a} / ridge") & (differences["b"] == f"{b} / ridge")].iloc[0]
            y = len(pairs) - 1 - k
            bx.plot([row["ci95_cell_low"], row["ci95_cell_high"]], [y, y], color=ps.INK, linewidth=ps.LINE["data"], zorder=3)
            bx.scatter([row["r2_a_minus_b"]], [y], s=22, color=ps.INK, zorder=4)
            value = f"{row['r2_a_minus_b']:+.3f}  [{row['ci95_cell_low']:.3f}, {row['ci95_cell_high']:.3f}]"
            bx.text(1.03, y, _minus(value), transform=bx.get_yaxis_transform(), ha="left", va="center",
                    fontsize=ps.SIZE["tick"])
        finish(bx, [words[label] for _, _, label in pairs], len(pairs), words["difference"])
        top += len(pairs) * row_mm + axis_mm + between_mm
    ps.save(fig, target("fig09_model_comparison", lang, out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    parser.add_argument("--figures-only", action="store_true", help="redraw the figures from the saved tables")
    args = parser.parse_args()
    ps.apply(args.lang)

    started = time.perf_counter()
    table = load()
    if args.figures_only or args.lang == "zh":   # redraw from the saved tables without refitting the models
        figure7(table, pd.read_csv(TABLES / "table7_vlm_vs_human.csv"), args.lang, args.out)
        figure8(pd.read_csv(TABLES / "table8_model_comparison.csv"), pd.read_csv(TABLES / "table8_paired_differences.csv"),
                args.lang, args.out)
        return
    anchors = {
        "n": len(table),
        "r_vlm_mean_vs_human_mean": pearsonr(table["vlm_restorative_average"], table["Average"]).statistic,
        "r_vlm_mean_vs_GVI": pearsonr(table["vlm_restorative_average"], table["GVI"]).statistic,
        "r_human_mean_vs_GVI": pearsonr(table["Average"], table["GVI"]).statistic,
        "n_spatial_cells_for_resampling": int(table["cell"].nunique()),
        "cell_size_deg": CELL_DEG, "n_resamples": N_BOOT,
    }
    t6, t7 = table6(table), table7(table)
    main_rows, all_scores, settings, comparisons, blocks, _ = table8(table)
    check = ridgecv_check(table)
    anchors["block_sizes_west_to_east"] = [int((blocks == b).sum()) for b in range(5)]
    anchors["block_lon_ranges"] = [[float(table.loc[blocks == b, "lon"].min()), float(table.loc[blocks == b, "lon"].max())]
                                   for b in range(5)]
    anchors["block_human_mean"] = [float(table.loc[blocks == b, "Average"].mean()) for b in range(5)]

    t6.round(6).to_csv(TABLES / "table6_cv_vs_human.csv", index=False)
    t7.round(6).to_csv(TABLES / "table7_vlm_vs_human.csv", index=False)
    main_rows.round(6).to_csv(TABLES / "table8_model_comparison.csv", index=False)
    all_scores.round(6).to_csv(TABLES / "table8_all_seeds.csv", index=False)
    settings.to_csv(TABLES / "table8_chosen_settings.csv", index=False)
    comparisons.round(6).to_csv(TABLES / "table8_paired_differences.csv", index=False)
    check.round(6).to_csv(TABLES / "check_ridgecv_feature_sets.csv", index=False)
    buffer = boundary_buffer_check(table)
    buffer.round(6).to_csv(TABLES / "check_boundary_buffer.csv", index=False)
    print(buffer.round(3).to_string(index=False), "\n")
    direct = text_prior_correlations(table)
    direct.round(6).to_csv(TABLES / "text_prior_direct_correlation.csv", index=False)
    print(direct.round(3).to_string(index=False), "\n")
    anchors["seconds"] = round(time.perf_counter() - started, 1)
    json.dump(anchors, open(TABLES / "check_anchors.json", "w"), indent=1)

    figure7(table, t7, args.lang, args.out)
    figure8(main_rows, comparisons, args.lang, args.out)
    pd.set_option("display.width", 250)
    print(json.dumps(anchors, indent=1))
    print(t6.round(3).to_string(index=False), "\n")
    print(t7.round(3).to_string(index=False), "\n")
    cols = ["feature_set", "model", "n_features", "r2", "rmse", "pearson_r", "r2_ci95_cell_low", "r2_ci95_cell_high",
            "r2_block1", "r2_block2", "r2_block3", "r2_block4", "r2_block5", "r2_forest_seed_min", "r2_forest_seed_max"]
    print(main_rows[cols].round(3).to_string(index=False), "\n")
    print(comparisons.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
