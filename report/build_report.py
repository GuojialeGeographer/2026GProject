"""Build the report in English or in Chinese: Markdown with placeholders -> DOCX -> PDF.

    uv run --with python-docx python report/build_report.py              # English, report/en/build/
    uv run --with python-docx python report/build_report.py --lang zh    # Chinese, report/zh/build/

The two texts are report/en/PyRestore_Report.md and report/zh/PyRestore_Report_zh.md: the same sections,
figures, tables and references in two languages. Every result in them is a placeholder such as
{{t8.vlm.ridge.r2}}. The values are read from docs/results/ and data/ when the report is built and each
value is rounded once, here, so both languages print the same numbers. References are cited by key and
numbered in the order of first use. Tables 6 and 9 to 12 are generated from the same files.
Needs pandoc, pdftotext and LibreOffice (soffice; see ``to_pdf`` for a machine without it).
Output: PyRestore_Report.docx and .pdf (with ``_zh`` in the Chinese names) and numbers.json with every
value that was inserted. With --publish the PDF is also copied to docs/. With PYRESTORE_STUDENT_ID set, the
cover also names the student number and the files are called ``*_submission``; they are not published.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "docs" / "results"
MINUS = "\u2212"
PUBLISH = False                     # set by --publish
SONG, HEI, LATIN, SANS, MONO = "Songti SC", "Heiti SC", "Times New Roman", "Arial", "Menlo"
COVER_LEADING = {"CoverName": 20.7, "CoverTitle": 20.7, "CoverInfo": 18.4}   # line heights in points
PHOTO_FIGURES = ("fig02_segmentation_examples", "fig11_milan_demo")        # stored as JPEG in the document

# Values measured by hand, not read from a result file: the test run and the fresh-folder check.
MEASURED = {"check.tests": "94", "check.nb.seconds": "189"}

# What differs between the two languages apart from the text itself.
TEXTS = {
    "en": {
        "source": HERE / "en" / "PyRestore_Report.md", "stem": "PyRestore_Report",
        "figures": [ROOT / "docs" / "figures"],
        "serif": LATIN, "sans": SANS,
        "header": "Python toolbox for urban restorative quality assessment from street-view imagery",
        "title": "Python toolbox for urban restorative quality assessment from street-view imagery (PyRestore project report)",
        "references": "References", "appendix": "Links and User Manual", "interval": "95% interval",
        "list": ", ", "student": "**Student:** Jiale Guo", "student_sep": ", ",
    },
    "zh": {
        "source": HERE / "zh" / "PyRestore_Report_zh.md", "stem": "PyRestore_Report_zh",
        "figures": [HERE / "zh" / "figures"],
        "serif": SONG, "sans": HEI,
        "header": "基于街景图像的城市恢复性品质评估 Python 工具箱",
        "title": "基于街景图像的城市恢复性品质评估 Python 工具箱（PyRestore 项目报告）",
        "references": "参考文献", "appendix": "链接与用户手册", "interval": "95% 区间",
        "list": "、", "student": "**学生：**Jiale Guo", "student_sep": "，",
    },
}
LANG, T, BUILD, SOURCE, STEM = "en", TEXTS["en"], HERE / "en" / "build", TEXTS["en"]["source"], TEXTS["en"]["stem"]


def configure(lang: str) -> None:
    """Choose the language of the build; the slides and the number check call this as well."""
    global LANG, T, BUILD, SOURCE, STEM, SONG, HEI
    LANG, T = lang, TEXTS[lang]
    BUILD, SOURCE, STEM = HERE / lang / "build", T["source"], T["stem"]
    SONG, HEI = T["serif"], T["sans"]                  # the East Asian fonts; the English text names the Latin ones


def language_argument(description: str) -> str:
    global PUBLISH
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--lang", choices=sorted(TEXTS), default="en", help="language of the text (default: en)")
    parser.add_argument("--publish", action="store_true", help="also copy the PDF or the slides to docs/")
    args = parser.parse_args()
    PUBLISH = args.publish
    return args.lang


def publish(product: Path, name: str | None = None) -> None:
    """With --publish, copy a product of the build to docs/, where the README and the project page link to it."""
    if PUBLISH:
        shutil.copyfile(product, ROOT / "docs" / (name or product.name))


def f(value: float, decimals: int, signed: bool = False) -> str:
    """Fixed decimals with a typographic minus; ``signed`` also prints the plus."""
    text = f"{abs(value):.{decimals}f}"
    if value < 0 and float(text) != 0:
        return MINUS + text
    return ("+" + text) if signed else text


# ------------------------------------------------------------------------------------------ numbers
def numbers() -> dict[str, str]:
    """Every value the text may quote, rounded once. Keys are the placeholder names."""
    n: dict[str, str] = {}
    t6 = pd.read_csv(RESULTS / "table6_cv_vs_human.csv").set_index("indicator")
    for name, row in t6.iterrows():
        n[f"t6.{name}.mean"], n[f"t6.{name}.sd"] = f(row["mean"], 3), f(row["sd"], 3)
        n[f"t6.{name}.r"] = f(row["r"], 2)
        n[f"t6.{name}.lo"], n[f"t6.{name}.hi"] = f(row["ci95_cell_low"], 2), f(row["ci95_cell_high"], 2)
    t7 = pd.read_csv(RESULTS / "table7_vlm_vs_human.csv")
    keys = {"Being-away": "away", "Coherence": "coherence", "Scope": "scope", "Fascination": "fascination",
            "Mean of four": "mean"}
    for _, row in t7.iterrows():
        k = keys[row["dimension"]]
        n[f"t7.{k}.r"] = f(row["r"], 2)
        n[f"t7.{k}.lo"], n[f"t7.{k}.hi"] = f(row["ci95_cell_low"], 2), f(row["ci95_cell_high"], 2)
        n[f"t7.{k}.rho"] = f(row["spearman_rho"], 2)
        n[f"t7.{k}.vlmmean"], n[f"t7.{k}.humanmean"] = f(row["vlm_mean"], 3), f(row["human_mean"], 3)
        n[f"t7.{k}.vlmsd"], n[f"t7.{k}.humansd"] = f(row["vlm_sd"], 3), f(row["human_sd"], 3)
        n[f"t7.{k}.diff"] = f(row["mean_difference_vlm_minus_human"], 3, signed=True)
        n[f"t7.{k}.sdratio"] = f(row["sd_ratio_vlm_over_human"], 2)
    n["t7.sdratio.min"] = f(t7["sd_ratio_vlm_over_human"].min(), 2)
    n["t7.sdratio.max"] = f(t7["sd_ratio_vlm_over_human"].max(), 2)
    n["t7.n"] = str(int(t7["n"].iloc[0]))

    t8 = pd.read_csv(RESULTS / "table8_model_comparison.csv")
    sets = {"none": "base", "CV (3)": "cv", "VLM (4)": "vlm", "CV + VLM (7)": "both"}
    for _, row in t8[t8["feature_set"].isin(sets)].iterrows():
        k = f"t8.{sets[row['feature_set']]}.{row['model']}"
        n[f"{k}.r2"], n[f"{k}.rmse"] = f(row["r2"], 3), f(row["rmse"], 3)
        n[f"{k}.lo"], n[f"{k}.hi"] = f(row["r2_ci95_cell_low"], 3), f(row["r2_ci95_cell_high"], 3)
        blocks = [row[f"r2_block{b}"] for b in range(1, 6)]
        n[f"{k}.blockmin"], n[f"{k}.blockmax"] = f(min(blocks), 3), f(max(blocks), 3)
        if row["model"] == "forest":
            n[f"{k}.seedmin"], n[f"{k}.seedmax"] = f(row["r2_forest_seed_min"], 3), f(row["r2_forest_seed_max"], 3)
    d = pd.read_csv(RESULTS / "table8_paired_differences.csv")
    pairs = {("VLM (4) / ridge", "CV (3) / ridge"): "vlm-cv.ridge",
             ("CV + VLM (7) / ridge", "VLM (4) / ridge"): "both-vlm.ridge",
             ("CV + VLM (7) / forest", "VLM (4) / forest"): "both-vlm.forest",
             ("VLM (4) / forest", "CV (3) / forest"): "vlm-cv.forest",
             ("CV + VLM (7) / ridge", "CV + VLM (7) / forest"): "ridge-forest.both",
             ("CV + VLM (7) / ridge", "none / mean"): "both-base.ridge"}
    for _, row in d.iterrows():
        k = pairs.get((row["a"], row["b"]))
        if k:
            n[f"d.{k}"] = f(row["r2_a_minus_b"], 3, signed=True)
            n[f"d.{k}.lo"], n[f"d.{k}.hi"] = f(row["ci95_cell_low"], 3), f(row["ci95_cell_high"], 3)
    check = pd.read_csv(RESULTS / "check_ridgecv_feature_sets.csv").set_index("feature_set")
    n["check.cv7vlm4"] = f(check.loc["CV7 + VLM4 (11)", "r2_ridgecv"], 3)
    n["check.cv7"] = f(check.loc["CV (7 descriptors)", "r2_ridgecv"], 3)
    anchors = json.loads((RESULTS / "check_anchors.json").read_text())
    n["anchor.vlm-gvi"] = f(anchors["r_vlm_mean_vs_GVI"], 2)
    n["anchor.cells"] = str(anchors["n_spatial_cells_for_resampling"])
    n["anchor.resamples"] = f"{anchors['n_resamples']:,}"
    n["anchor.blocksize"] = str(anchors["block_sizes_west_to_east"][0])
    moran = pd.read_csv(RESULTS / "shenzhen_moran.csv").set_index("variable")
    n["moran.vlm"], n["moran.human"] = f(moran.loc["vlm_restorative_average", "global_moran_i"], 2), f(moran.loc["Average", "global_moran_i"], 2)
    n["moran.vlm.p"], n["moran.human.p"] = f(moran.loc["vlm_restorative_average", "pseudo_p"], 3), f(moran.loc["Average", "pseudo_p"], 3)
    match = pd.read_csv(ROOT / "data" / "shenzhen" / "matching_report.csv").iloc[0]
    n["sz.rows"], n["sz.images"] = str(int(match["n_reference_rows"])), f"{int(match['n_local_images_indexed']):,}"
    n["sz.matched"], n["sz.unmatched"] = str(int(match["n_matched"])), str(int(match["n_unmatched"]))
    other = pd.read_csv(RESULTS / "check_extractor_other_batch.csv").set_index("feature")
    n["other.n"] = str(int(other["n"].iloc[0]))
    for name in ("vegetation", "sky", "building"):
        n[f"other.{name}"] = f(other.loc[f"seg_{name}", "pearson_r"], 3)

    # Milan
    table = pd.read_csv(RESULTS / "milan_indicators.csv")
    n["mi.n"] = str(len(table))
    counts = table["setting"].value_counts()
    n["mi.n.park"], n["mi.n.street"] = str(int(counts["park edge"])), str(int(counts["street"]))
    by = table.groupby("setting")[["GVI", "SVF", "enclosure", "vlm_restorative_average"]].mean()
    for setting, key in (("park edge", "park"), ("street", "street")):
        n[f"mi.{key}.score"] = f(by.loc[setting, "vlm_restorative_average"], 2)
        n[f"mi.{key}.gvi"], n[f"mi.{key}.svf"] = f(by.loc[setting, "GVI"], 3), f(by.loc[setting, "SVF"], 3)
        n[f"mi.{key}.enclosure"] = f(by.loc[setting, "enclosure"], 3)
    for column, key in (("GVI", "gvi"), ("SVF", "svf"), ("enclosure", "enclosure")):
        n[f"mi.{key}.mean"], n[f"mi.{key}.min"], n[f"mi.{key}.max"] = (f(table[column].mean(), 3), f(table[column].min(), 3),
                                                                   f(table[column].max(), 3))
    score = table["vlm_restorative_average"]
    n["mi.score.mean"], n["mi.score.min"], n["mi.score.max"] = f(score.mean(), 2), f(score.min(), 2), f(score.max(), 2)
    n["mi.score-gvi.r"] = f(score.corr(table["GVI"]), 2)
    top = table.sort_values(["vlm_restorative_average", "capture_id"], ascending=[False, True]).iloc[0]
    n["mi.top.id"], n["mi.top.score"], n["mi.top.gvi"] = top["capture_id"], f(top["vlm_restorative_average"], 2), f(top["GVI"], 3)
    repeat = pd.read_csv(RESULTS / "milan_vlm_repeat_10_photos.csv").set_index("field")
    n["rep.mean.mad"], n["rep.mean.max"] = f(repeat.loc["vlm_restorative_average", "mean_abs_difference"], 3), f(repeat.loc["vlm_restorative_average", "max_abs_difference"], 3)
    n["rep.mean.r"] = f(repeat.loc["vlm_restorative_average", "pearson_r"], 2)
    n["rep.coherence.mad"], n["rep.coherence.r"] = f(repeat.loc["vlm_coherence", "mean_abs_difference"], 3), f(repeat.loc["vlm_coherence", "pearson_r"], 2)
    n["rep.away.r"] = f(repeat.loc["vlm_being_away", "pearson_r"], 2)
    record = json.loads((RESULTS / "milan_vlm_run_record.json").read_text())
    n["run.seconds"] = f(record["seconds"], 0)
    n["run.requests"] = str(record["requests_first_pass"] + record["requests_repeat"])
    n["run.usd"] = f(record["usd_list_price_first_pass"] + record["usd_list_price_repeat"], 3)
    bonnet = pd.read_csv(RESULTS / "milan_bonnet_effect.csv").set_index("indicator")
    for name, key in (("GVI", "gvi"), ("SVF", "svf"), ("enclosure", "enclosure")):
        n[f"bonnet.{key}"] = f(bonnet.loc[name, "mean_abs_change"], 3)
    log = json.loads((ROOT / "data" / "milan" / "selection_log.json").read_text())
    n["mi.candidates"], n["mi.blurred"] = str(log["candidates_within_radius"]), str(log["dropped_as_blurred"])
    n["mi.crop"] = f(100 * log["bonnet_crop_fraction_from_bottom"], 1)

    # worked example
    ex = pd.read_csv(ROOT / "data" / "example" / "cv_features.csv").iloc[0]
    exv = pd.read_csv(ROOT / "data" / "example" / "vlm_scores.csv").iloc[0]
    n["ex.gvi"], n["ex.svf"], n["ex.enclosure"] = f(ex["GVI"], 3), f(ex["SVF"], 3), f(ex["enclosure"], 3)
    n["ex.terrain"] = f(100 * ex["seg_terrain"], 1)
    n["ex.mean"] = f(exv["vlm_restorative_average"], 2)
    for name in ("being_away", "coherence", "scope", "fascination"):
        n[f"ex.{name}"] = f(exv[f"vlm_{name}"], 2)
    t8 = pd.read_csv(RESULTS / "table8_model_comparison.csv")
    for name, key in (("Prior (1)", "prior"), ("VLM + prior (5)", "vlmprior"), ("Text (4)", "text"),
                      ("Text, prior in prompt (4)", "textprior"), ("Text, prior in prompt + VLM (8)", "textpriorvlm")):
        for _, row in t8[t8["feature_set"] == name].iterrows():
            k = f"t8.{key}.{row['model']}"
            n[f"{k}.r2"], n[f"{k}.rmse"] = f(row["r2"], 3), f(row["rmse"], 3)
            n[f"{k}.lo"], n[f"{k}.hi"] = f(row["r2_ci95_cell_low"], 3), f(row["r2_ci95_cell_high"], 3)
            blocks = [row[f"r2_block{b}"] for b in range(1, 6)]
            n[f"{k}.blockmin"], n[f"{k}.blockmax"] = f(min(blocks), 3), f(max(blocks), 3)
            if row["model"] == "forest":
                n[f"{k}.seedmin"], n[f"{k}.seedmax"] = f(row["r2_forest_seed_min"], 3), f(row["r2_forest_seed_max"], 3)
    differences = pd.read_csv(RESULTS / "table8_paired_differences.csv")
    pairs = {("VLM + prior (5) / ridge", "VLM (4) / ridge"): "vlmprior-vlm.ridge",
             ("VLM + prior (5) / ridge", "Prior (1) / ridge"): "vlmprior-prior.ridge",
             ("Prior (1) / ridge", "VLM (4) / ridge"): "prior-vlm.ridge",
             ("VLM + prior (5) / forest", "VLM (4) / forest"): "vlmprior-vlm.forest",
             ("VLM + prior (5) / forest", "Prior (1) / forest"): "vlmprior-prior.forest",
             ("VLM + prior (5) / ridge", "VLM + prior (5) / forest"): "ridge-forest.vlmprior",
             ("Text, prior in prompt (4) / ridge", "Text (4) / ridge"): "textprior-text.ridge",
             ("Text, prior in prompt (4) / ridge", "VLM + prior (5) / ridge"): "textprior-vlmprior.ridge",
             ("Text, prior in prompt (4) / ridge", "VLM (4) / ridge"): "textprior-vlm.ridge",
             ("Text, prior in prompt + VLM (8) / ridge", "Text, prior in prompt (4) / ridge"): "textpriorvlm-textprior.ridge",
             ("Text, prior in prompt + VLM (8) / ridge", "VLM + prior (5) / ridge"): "textpriorvlm-vlmprior.ridge",
             ("Text (4) / ridge", "VLM (4) / ridge"): "text-vlm.ridge",
             ("Text, prior in prompt (4) / forest", "Text (4) / forest"): "textprior-text.forest",
             ("Text, prior in prompt (4) / forest", "VLM + prior (5) / forest"): "textprior-vlmprior.forest",
             ("Text, prior in prompt + VLM (8) / forest", "Text, prior in prompt (4) / forest"): "textpriorvlm-textprior.forest"}
    for _, row in differences.iterrows():
        k = pairs.get((row["a"], row["b"]))
        if k:
            n[f"d.{k}"] = f(row["r2_a_minus_b"], 3, signed=True)
            n[f"d.{k}.lo"], n[f"d.{k}.hi"] = f(row["ci95_cell_low"], 3), f(row["ci95_cell_high"], 3)
    buffer = pd.read_csv(RESULTS / "check_boundary_buffer.csv").set_index("feature_set")
    n["buf.n"] = str(int(buffer["images_left_out_of_training"].iloc[0]))
    for name, key in (("VLM (4)", "vlm"), ("Prior (1)", "prior"), ("VLM + prior (5)", "vlmprior")):
        n[f"buf.{key}"] = f(buffer.loc[name, "r2_with_buffer"], 3)
    sky = pd.read_csv(RESULTS / "check_sky_road_vegetation.csv").set_index("b")["pearson_r"]
    n["sky.road"], n["sky.vegetation"] = f(sky["seg_road"], 2), f(sky["seg_vegetation"], 2)
    settings = pd.read_csv(RESULTS / "table8_chosen_settings.csv")
    k_values = settings[(settings["feature_set"] == "VLM + prior (5)") & (settings["model"] == "ridge")]["prior_k"]
    counts = k_values.astype(int).value_counts()
    n["prior.k.main"], n["prior.k.main.folds"] = str(counts.index[0]), str(int(counts.iloc[0]))
    n["prior.k.other"] = T["list"].join(str(k) for k in counts.index[1:])
    n["prior.k.other.folds"] = str(int(counts.iloc[1:].sum()))
    t7 = pd.read_csv(RESULTS / "table7_vlm_vs_human.csv")
    four = t7[t7["dimension"] != "Mean of four"]["sd_ratio_vlm_over_human"]
    n["t7.sdpct.min"], n["t7.sdpct.max"] = f(100 * four.min(), 0), f(100 * four.max(), 0)
    n["t7.sdpct.mean"] = f(100 * t7[t7["dimension"] == "Mean of four"]["sd_ratio_vlm_over_human"].iloc[0], 0)
    record = json.loads((RESULTS / "milan_vlm_run_record.json").read_text())
    n["run.usd.first"] = f(record["usd_list_price_first_pass"], 5)
    n["run.requests.first"] = str(record["requests_first_pass"])
    fewer = pd.read_csv(RESULTS / "check_fewer_rated_images.csv").set_index("rated_images_per_fold")
    n["few.draws"] = str(int(fewer["draws"].max()))
    for size, row in fewer.iterrows():
        k = f"few.n{size}"
        n[f"{k}.vlm"], n[f"{k}.both"] = f(row["r2_vlm_median"], 3), f(row["r2_vlm_prior_median"], 3)
        n[f"{k}.vlm.lo"], n[f"{k}.vlm.hi"] = f(row["r2_vlm_p10"], 3), f(row["r2_vlm_p90"], 3)
        n[f"{k}.both.lo"], n[f"{k}.both.hi"] = f(row["r2_vlm_prior_p10"], 3), f(row["r2_vlm_prior_p90"], 3)
        n[f"{k}.helps"], n[f"{k}.perblock"] = str(int(row["draws_where_prior_helps"])), str(int(row["per_block"]))
    direct = pd.read_csv(RESULTS / "text_prior_direct_correlation.csv").set_index("similar_images_k")
    for k, row in direct.iterrows():
        n[f"tp.r.k{k}"] = f(row["r"], 2)
        n[f"tp.r.k{k}.lo"], n[f"tp.r.k{k}.hi"] = f(row["ci95_cell_low"], 2), f(row["ci95_cell_high"], 2)
    run = json.loads((RESULTS / "text_prior_run_record.json").read_text())
    n["tp.scores"], n["tp.prompts"] = f"{run['scores']:,}", f"{run['different_prompts']:,}"
    n["tp.usd"] = f(run["usd_list_price"], 2)
    example = pd.read_csv(ROOT / "data" / "example" / "cv_features.csv").iloc[0]
    n["ex.gvi.pct"] = f(100 * example["GVI"], 1)
    n.update(MEASURED)
    return n


# ------------------------------------------------------------------------------------------- tables
def pipe(header: list[str], align: str, rows: list[list[str]], widths: list[int] | None = None) -> str:
    """A Markdown pipe table. ``align`` has one of l, r, c per column; ``widths`` are relative."""
    marks = {"l": (":", "-"), "r": ("-", ":"), "c": (":", ":")}
    widths = widths or [3] * len(header)
    rule = [marks[a][0] + "-" * max(1, w) + marks[a][1] for a, w in zip(align, widths, strict=True)]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(rule) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


WORDS = {
    "en": {
        "indicators": {"GVI": "Green view index", "SVF": "Sky share", "enclosure": "Enclosure"},
        "cv_header": ["Indicator", "Mean", "SD", "Min", "Max", "*r*", "95% interval"],
        "dimensions": {"Being-away": "Being away", "Coherence": "Coherence", "Scope": "Scope", "Fascination": "Fascination",
                       "Mean of four": "Mean of four"},
        "vlm_header": ["Dimension", "*r*", "95% interval", "VLM mean", "Human mean", "Mean difference", "VLM SD", "Human SD",
                       "SD ratio"],
        "image_sets": {"none": "None (training-block mean)", "CV (3)": "Visual indicators (3)", "VLM (4)": "VLM scores (4)",
                       "CV + VLM (7)": "Visual indicators + VLM scores (7)", "Prior (1)": "Prior rating (1)",
                       "VLM + prior (5)": "VLM scores + prior rating (5)"},
        "text_sets": {"Text (4)": "Description scores, no prior knowledge (4)",
                      "Text, prior in prompt (4)": "Description scores, with prior knowledge (4)",
                      "Text, prior in prompt + VLM (8)": "Description scores with prior knowledge + VLM scores (8)"},
        "comparison_header": ["Features (number)", "*R*²", "95% interval", "RMSE", "Block 1", "Block 2", "Block 3", "Block 4",
                              "Block 5"],
        "tools_header": ["Tool", "Version", "Use"],
        "tools": [["**Software**"],
                  ["Python", "python", "programming language"],
                  ["pandas, NumPy, PyYAML", ("pandas", "numpy", "pyyaml"), "tables and arrays; reading the task and configuration files"],
                  ["PyTorch, Transformers", ("torch", "transformers"), "running the SegFormer-B0 segmentation model"],
                  ["OpenAI Python client, Streamlit", ("openai", "streamlit"), "requests to the VLM service; the local upload page"],
                  ["scikit-learn, SciPy", ("scikit-learn", "scipy"),
                   "ridge regression, random forest, block cross-validation, correlation coefficients"],
                  ["GeoPandas, esda, libpysal", ("geopandas", "esda", "libpysal"), "GeoPackage export; Moran's I and spatial weights"],
                  ["pytest, pytest-cov, ruff, nbclient", ("pytest", "pytest-cov", "ruff", "nbclient"),
                   "tests, coverage, code style check, running the notebooks"],
                  ["**Drawing tools**"],
                  ["Matplotlib, folium", ("matplotlib", "folium"), "charts, static maps and specification diagrams; interactive maps"],
                  ["draw.io", (), "the schematic of Figure 1"],
                  ["**Platforms**"],
                  ["uv", (), "project environment and locked dependencies"],
                  ["git, GitHub, GitHub Actions", (), "version control, hosting, automatic runs of the tests and notebooks"],
                  ["Jupyter notebook", (), "two cases with step-by-step explanations"],
                  ["Hugging Face model hub", (), "weights of SegFormer-B0"]],
    },
    "zh": {
        "indicators": {"GVI": "绿视率", "SVF": "天空占比", "enclosure": "围合度"},
        "cv_header": ["指标", "均值", "标准差", "最小", "最大", "*r*", "95% 区间"],
        "dimensions": {"Being-away": "远离日常", "Coherence": "连贯性", "Scope": "延展性", "Fascination": "吸引力",
                       "Mean of four": "四维均值"},
        "vlm_header": ["维度", "*r*", "95% 区间", "VLM 均值", "人工均值", "均值差", "VLM 标准差", "人工标准差", "标准差之比"],
        "image_sets": {"none": "无（训练块均值）", "CV (3)": "视觉指标（3）", "VLM (4)": "VLM 评分（4）",
                       "CV + VLM (7)": "视觉指标 + VLM 评分（7）", "Prior (1)": "先验评分（1）",
                       "VLM + prior (5)": "VLM 评分 + 先验评分（5）"},
        "text_sets": {"Text (4)": "描述评分，不带先验知识（4）", "Text, prior in prompt (4)": "描述评分，带先验知识（4）",
                      "Text, prior in prompt + VLM (8)": "描述评分带先验知识 + VLM 评分（8）"},
        "comparison_header": ["特征（个数）", "*R*²", "95% 区间", "RMSE", "块 1", "块 2", "块 3", "块 4", "块 5"],
        "tools_header": ["工具", "版本", "用途"],
        "tools": [["**软件**"],
                  ["Python", "python", "编程语言"],
                  ["pandas、NumPy、PyYAML", ("pandas", "numpy", "pyyaml"), "表格和数组；读任务文件和配置文件"],
                  ["PyTorch、Transformers", ("torch", "transformers"), "运行分割模型 SegFormer-B0"],
                  ["OpenAI Python client、Streamlit", ("openai", "streamlit"), "向 VLM 服务发请求；本机运行的上传页面"],
                  ["scikit-learn、SciPy", ("scikit-learn", "scipy"), "岭回归、随机森林、分块交叉验证、相关系数"],
                  ["GeoPandas、esda、libpysal", ("geopandas", "esda", "libpysal"), "导出 GeoPackage；莫兰指数和空间权重"],
                  ["pytest、pytest-cov、ruff、nbclient", ("pytest", "pytest-cov", "ruff", "nbclient"),
                   "测试、覆盖率、代码风格检查、运行 notebook"],
                  ["**制图工具**"],
                  ["Matplotlib、folium", ("matplotlib", "folium"), "统计图、静态地图和规格图；交互地图"],
                  ["draw.io", (), "图 1 的示意图"],
                  ["**平台**"],
                  ["uv", (), "项目环境和锁定的依赖"],
                  ["git、GitHub、GitHub Actions", (), "版本管理、托管、自动运行测试和 notebook"],
                  ["Jupyter notebook", (), "两个带步骤说明的案例"],
                  ["Hugging Face 模型库", (), "SegFormer-B0 的权重"]],
    },
}


def table_cv() -> str:
    """Table 9: the three visual indicators and their correlation with the human rating."""
    t = pd.read_csv(RESULTS / "table6_cv_vs_human.csv")
    names = WORDS[LANG]["indicators"]
    rows = [[names[r["indicator"]], f(r["mean"], 3), f(r["sd"], 3), f(r["min"], 3), f(r["max"], 3),
             f(r["r"], 2), f"[{f(r['ci95_cell_low'], 2)}, {f(r['ci95_cell_high'], 2)}]"] for _, r in t.iterrows()]
    return pipe(WORDS[LANG]["cv_header"], "lrrrrrl", rows, [12, 7, 7, 7, 7, 7, 13])


def table_vlm() -> str:
    """Table 10: the VLM scores next to the human ratings, one row per dimension."""
    t = pd.read_csv(RESULTS / "table7_vlm_vs_human.csv")
    names = WORDS[LANG]["dimensions"]
    rows = []
    for _, r in t.iterrows():
        cells = [names[r["dimension"]], f(r["r"], 2), f"[{f(r['ci95_cell_low'], 2)}, {f(r['ci95_cell_high'], 2)}]",
                 f(r["vlm_mean"], 3), f(r["human_mean"], 3), f(r["mean_difference_vlm_minus_human"], 3, signed=True),
                 f(r["vlm_sd"], 3), f(r["human_sd"], 3), f(r["sd_ratio_vlm_over_human"], 2)]
        if r["dimension"] == "Mean of four":
            cells = [f"**{c}**" for c in cells]
        rows.append(cells)
    return pipe(WORDS[LANG]["vlm_header"], "lrlrrrrrr", rows, [12, 6, 13, 9, 9, 8, 10, 10, 10])


def comparison(names: dict[str, str]) -> str:
    """The ridge rows of the model comparison for the given feature sets; the forest rows stay in the result file."""
    t = pd.read_csv(RESULTS / "table8_model_comparison.csv")
    t = t[t["model"] != "forest"].set_index("feature_set")
    rows = []
    for name, label in names.items():
        r = t.loc[name]
        rows.append([label, f(r["r2"], 3), f"[{f(r['r2_ci95_cell_low'], 3)}, {f(r['r2_ci95_cell_high'], 3)}]",
                     f(r["rmse"], 3), *[f(r[f"r2_block{b}"], 3) for b in range(1, 6)]])
    return pipe(WORDS[LANG]["comparison_header"], "lrlrrrrrr", rows, [28, 7, 15, 7, 7, 7, 7, 7, 7])


def table_image() -> str:
    """Table 11: feature sets computed from the photo."""
    return comparison(WORDS[LANG]["image_sets"])


def table_text() -> str:
    """Table 12: feature sets computed from the description of the photo."""
    return comparison(WORDS[LANG]["text_sets"])


def tools() -> str:
    """Table 6: software, drawing tools and platforms; versions are those of the locked environment."""
    rows = []
    for row in WORDS[LANG]["tools"]:
        if len(row) == 1:
            rows.append([row[0], "", ""])
        elif row[1] == "python":
            rows.append([row[0], f"{sys.version_info.major}.{sys.version_info.minor}", row[2]])
        else:
            versions = T["list"].join(".".join(metadata.version(package).split(".")[:2]) for package in row[1])
            rows.append([row[0], versions, row[2]])
    return pipe(WORDS[LANG]["tools_header"], "lll", rows, [14, 8, 18])


# --------------------------------------------------------------------------------------------- text
CONTENTS_TABLE = "contents"             # marks the table that holds the contents, which keeps its own layout
PAGE_BREAK = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'


def toc_block(entries: list[tuple[int, str, int | None]]) -> str:
    """The contents in two columns: a table without borders whose cells hold the entries (level, title, page).

    The abstract and the contents share one page, so the entries are set in two columns. The second column
    starts at the chapter heading that divides the entries most evenly. The page numbers come from the
    previous pass of the build.
    """
    width, gap = 9638, 227                                  # text width and half the space between the columns
    inner = width // 2 - gap

    def rpr(level: int, page: bool = False) -> str:
        fonts = f'<w:rFonts w:ascii="{LATIN}" w:hAnsi="{LATIN}" w:eastAsia="{SONG}"/>'
        if page:
            return (f'<w:rPr>{fonts}{"<w:b/>" if level == 1 else ""}<w:sz w:val="20"/><w:szCs w:val="20"/>'
                    '<w:color w:val="333333"/></w:rPr>')
        if level == 1:
            return f'<w:rPr>{fonts}<w:b/><w:sz w:val="21"/><w:szCs w:val="21"/><w:color w:val="1A1A1A"/></w:rPr>'
        return f'<w:rPr>{fonts}<w:sz w:val="20"/><w:szCs w:val="20"/><w:color w:val="2B2B2B"/></w:rPr>'

    def paragraph(level: int, title: str, page: int | None, first: bool) -> str:
        text = title.replace("&", "&amp;").replace("<", "&lt;")
        before = 0 if first else (70 if level == 1 else 0)
        line = 256 if level == 1 else 246
        return (f'<w:p><w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{inner}"/></w:tabs>'
                f'<w:spacing w:before="{before}" w:after="{16 if level == 1 else 8}" w:line="{line}" w:lineRule="exact"/>'
                f'<w:ind w:left="{(level - 1) * 300}"/><w:jc w:val="left"/></w:pPr>'
                f'<w:r>{rpr(level)}<w:t xml:space="preserve">{text}</w:t></w:r><w:r>{rpr(level, True)}<w:tab/></w:r>'
                f'<w:r>{rpr(level, True)}<w:t>{page or ""}</w:t></w:r></w:p>')

    chapters = [i for i, (level, _, _) in enumerate(entries) if level == 1 and i > 0]
    split = min(chapters, key=lambda i: abs(2 * i - len(entries)))
    cells = ""
    for column, part in enumerate((entries[:split], entries[split:])):
        margins = f'<w:tcMar><w:left w:w="{gap if column else 0}" w:type="dxa"/><w:right w:w="{0 if column else gap}" w:type="dxa"/></w:tcMar>'
        body = "".join(paragraph(level, title, page, i == 0) for i, (level, title, page) in enumerate(part))
        cells += f'<w:tc><w:tcPr><w:tcW w:w="{width // 2}" w:type="dxa"/>{margins}</w:tcPr>{body}</w:tc>'
    table = (f'<w:tbl><w:tblPr><w:tblW w:w="{width}" w:type="dxa"/><w:tblLayout w:type="fixed"/>'
             f'<w:tblCaption w:val="{CONTENTS_TABLE}"/></w:tblPr>'
             f'<w:tblGrid><w:gridCol w:w="{width // 2}"/><w:gridCol w:w="{width // 2}"/></w:tblGrid><w:tr>{cells}</w:tr></w:tbl>')
    return "```{=openxml}\n" + table + "\n```"


def headings(text: str) -> list[tuple[int, str]]:
    found = []
    for line in re.sub(r"```.*?```", "", text, flags=re.S).splitlines():
        match = re.match(r"^(#{1,2}) (.+?)(\s*\{.*\})?$", line)
        if match and ".unlisted" not in line:
            found.append((len(match.group(1)), match.group(2).strip()))
    return found


def resolve(text: str, n: dict[str, str], pages: dict[str, int]) -> tuple[str, set[str]]:
    used: set[str] = set()
    generated = {"table:cv": table_cv, "table:vlm": table_vlm, "table:image": table_image, "table:text": table_text,
                 "table:tools": tools}

    def replace(match: re.Match) -> str:
        key = match.group(1)
        if key == "pagebreak":
            return PAGE_BREAK
        if key == "toc":
            return toc_block([(level, title, pages.get(title)) for level, title in headings(text)])
        if key in generated:
            return generated[key]()
        unsigned = key.startswith("u:")                # {{u:key}}: a difference written after a word such as "higher by"
        key = key.removeprefix("u:")
        if key not in n:
            raise SystemExit(f"unknown placeholder {{{{{key}}}}}")
        used.add(key)
        return n[key].lstrip("+") if unsigned else n[key]
    return re.sub(r"\{\{([^{}]+)\}\}", replace, text), used


# ---------------------------------------------------------------------------------------- citations
CITATION = re.compile(r"\[@([a-z0-9]+(?:; ?@[a-z0-9]+)*)\]")


def cite(numbers: list[int]) -> str:
    """``[3]``, ``[3, 7]`` or, for three or more in a row, ``[3–5]``."""
    numbers = sorted(set(numbers))
    parts, start = [], 0
    for i in range(1, len(numbers) + 1):
        if i == len(numbers) or numbers[i] != numbers[i - 1] + 1:
            run = numbers[start:i]
            parts += [f"{run[0]}–{run[-1]}"] if len(run) >= 3 else [str(k) for k in run]
            start = i
    return "[" + ", ".join(parts) + "]"


def citations(text: str) -> str:
    """Number the references in the order in which the text first cites them.

    The text cites a work by its key, ``[@kaplan]`` or ``[@han; @lei]``, and the reference list has one
    line ``[@key]: entry`` per work. The numbers are assigned here, so text and list cannot disagree; a
    key without an entry or an entry that is never cited stops the build. An appendix may follow the
    list: everything from the next first-level heading on is kept as it is.
    """
    body, heading, listing = text.partition(f"# {T['references']}")
    after = re.search(r"^# ", listing, flags=re.M)
    listing, appendix = (listing[: after.start()], listing[after.start():]) if after else (listing, "")
    entries = dict(re.findall(r"^\[@([a-z0-9]+)\]: (.+)$", listing, flags=re.M))
    order: list[str] = []

    def number(match: re.Match) -> str:
        keys = [key.strip().removeprefix("@") for key in match.group(1).split(";")]
        for key in keys:
            if key not in entries:
                raise SystemExit(f"cited but not in the reference list: {key}")
            if key not in order:
                order.append(key)
        return cite([order.index(key) + 1 for key in keys])

    body = CITATION.sub(number, body)
    never = [key for key in entries if key not in order]
    if never:
        raise SystemExit(f"in the reference list but never cited: {never}")
    numbered = "\n\n".join(f"[{i}] {entries[key]}" for i, key in enumerate(order, start=1))
    return f'{body}{heading}\n\n::: {{custom-style="References"}}\n{numbered}\n:::\n\n{appendix}'


# ------------------------------------------------------------------------------------------- images
def images() -> None:
    """Copies of the figures for the document: 2400 px wide, photos as JPEG."""
    out = BUILD / "img"
    out.mkdir(parents=True, exist_ok=True)
    for path in [path for folder in (*T["figures"], HERE / "assets") for path in sorted(folder.glob("*.png"))]:
        picture = Image.open(path).convert("RGB")
        if picture.width > 2400:
            picture = picture.resize((2400, round(picture.height * 2400 / picture.width)), Image.LANCZOS)
        if path.stem.removesuffix("_zh") in PHOTO_FIGURES:
            picture.save(out / f"{path.stem}.jpg", quality=92, dpi=(360, 360))
        else:
            picture.save(out / f"{path.stem}.png", optimize=True, dpi=(360, 360))


# ---------------------------------------------------------------------------------- reference styles
def set_fonts(style, latin: str, east: str, size: float, bold: bool | None = None, colour: str = "1A1A1A") -> None:
    style.font.name, style.font.size = latin, Pt(size)
    if bold is not None:
        style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(colour)
    style.font.italic = False
    properties = style.element.get_or_add_rPr()
    fonts = properties.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        properties.insert(0, fonts)
    for attribute in list(fonts.attrib):
        del fonts.attrib[attribute]
    for attribute, value in (("w:ascii", latin), ("w:hAnsi", latin), ("w:cs", latin), ("w:eastAsia", east)):
        fonts.set(qn(attribute), value)


def spacing(style, before: float, after: float, line: float = 1.3, keep: bool = False) -> None:
    fmt = style.paragraph_format
    fmt.space_before, fmt.space_after = Pt(before), Pt(after)
    fmt.line_spacing_rule, fmt.line_spacing = WD_LINE_SPACING.MULTIPLE, line
    fmt.keep_with_next = keep
    fmt.first_line_indent = fmt.left_indent = Mm(0)


def field(paragraph, instruction: str) -> None:
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, instruction), ("separate", None), (None, "1"), ("end", None)):
        if kind:
            char = OxmlElement("w:fldChar")
            char.set(qn("w:fldCharType"), kind)
            run._r.append(char)
        elif text == instruction:
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = f" {instruction} "
            run._r.append(instr)
        else:
            t = OxmlElement("w:t")
            t.text = text
            run._r.append(t)


def enable_cjk_spacing(ppr) -> None:
    # The three elements go where the schema expects them, before spacing, ind and jc.
    # overflowPunct stays "1". LibreOffice then keeps line-end punctuation inside the margin
    # (punctuation-wrap="simple"). With "0", or without the element, it hangs the mark in the margin and
    # leaves it out of the PDF. "1" is also what Word assumes when the element is absent.
    for tag in ("w:overflowPunct", "w:autoSpaceDE", "w:autoSpaceDN"):
        for old in ppr.findall(qn(tag)):
            ppr.remove(old)
    before_tags = {qn(t) for t in ("w:pStyle", "w:keepNext", "w:keepLines", "w:pageBreakBefore",
                                   "w:framePr", "w:widowControl", "w:numPr", "w:suppressLineNumbers",
                                   "w:pBdr", "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap")}
    pos = 0
    for idx, child in enumerate(ppr):
        if child.tag in before_tags:
            pos = idx + 1
    for tag, val in (("w:overflowPunct", "1"), ("w:autoSpaceDE", "1"), ("w:autoSpaceDN", "1")):
        el = OxmlElement(tag)
        el.set(qn("w:val"), val)
        ppr.insert(pos, el)
        pos += 1


PROSE = {"zh": (2.0, 1.0), "en": (4.5, 1.2)}        # space after a paragraph in points, line spacing


# Paragraphs set slightly tighter so that the last characters stay on the line. Without hanging punctuation the
# second question in 1.3 would otherwise break between "R" and "²？". Values are in twentieths of a point.
TIGHTEN: dict[str, int] = {"采用视觉指标获得更高的": -6}


def tighten(paragraph, twentieths: int) -> None:
    before = {qn(t) for t in ("w:rStyle", "w:rFonts", "w:b", "w:bCs", "w:i", "w:iCs", "w:caps", "w:smallCaps",
                              "w:strike", "w:dstrike", "w:outline", "w:shadow", "w:emboss", "w:imprint",
                              "w:noProof", "w:snapToGrid", "w:vanish", "w:webHidden", "w:color")}
    for run in paragraph.runs:
        rpr = run._r.get_or_add_rPr()
        for old in rpr.findall(qn("w:spacing")):
            rpr.remove(old)
        spacing = OxmlElement("w:spacing")
        spacing.set(qn("w:val"), str(twentieths))
        position = 0
        for index, child in enumerate(rpr):
            if child.tag in before:
                position = index + 1
        rpr.insert(position, spacing)


def set_first_line_chars(paragraph, chars: int = 200, twips: int = 420) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    ind = ppr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        ppr.append(ind)
    ind.set(qn("w:firstLine"), str(twips))
    ind.set(qn("w:firstLineChars"), str(chars))


def reference(path: Path) -> None:
    """The reference document that gives pandoc its styles, page size, header and footer."""
    data = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout
    path.write_bytes(data)
    doc = Document(path)
    doc_defaults = doc.styles.element.find(qn("w:docDefaults"))
    defaults = doc_defaults.find(qn("w:rPrDefault")).find(qn("w:rPr"))
    fonts = defaults.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        defaults.insert(0, fonts)
    for attribute in list(fonts.attrib):
        del fonts.attrib[attribute]
    for attribute, value in (("w:ascii", LATIN), ("w:hAnsi", LATIN), ("w:cs", LATIN), ("w:eastAsia", SONG)):
        fonts.set(qn(attribute), value)
    ppr_default = doc_defaults.find(qn("w:pPrDefault"))
    if ppr_default is None:
        ppr_default = OxmlElement("w:pPrDefault")
        doc_defaults.append(ppr_default)
    default_ppr = ppr_default.find(qn("w:pPr"))
    if default_ppr is None:
        default_ppr = OxmlElement("w:pPr")
        ppr_default.append(default_ppr)
    enable_cjk_spacing(default_ppr)
    styles = doc.styles
    present = {style.name for style in styles}
    for name, kind in (("Source Code", WD_STYLE_TYPE.PARAGRAPH), ("Verbatim Char", WD_STYLE_TYPE.CHARACTER),
                       ("Captioned Figure", WD_STYLE_TYPE.PARAGRAPH), ("Figure", WD_STYLE_TYPE.PARAGRAPH)):
        if name not in present:
            styles.add_style(name, kind).base_style = styles["Normal"] if kind == WD_STYLE_TYPE.PARAGRAPH else None
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text"):
        set_fonts(styles[name], LATIN, SONG, 10.5)
        spacing(styles[name], 0, *PROSE[LANG])           # Chinese: indented first lines; English: space between paragraphs
        styles[name].paragraph_format.widow_control = True
        enable_cjk_spacing(styles[name].element.get_or_add_pPr())
    for name in ("Body Text", "First Paragraph"):
        styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    spacing(styles["Compact"], 0, 1.0, min(1.2, PROSE[LANG][1]))
    styles["Compact"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    styles["Block Text"].paragraph_format.left_indent = Mm(6)
    for name, size, before, after in (("Heading 1", 15.5, 13, 5), ("Heading 2", 12.5, 8, 3), ("Heading 3", 11, 7, 3)):
        set_fonts(styles[name], SANS, HEI, size, bold=True, colour="141414")
        spacing(styles[name], before, after, 1.15, keep=True)
        styles[name].paragraph_format.keep_together = True
        styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        enable_cjk_spacing(styles[name].element.get_or_add_pPr())
    for name in ("Table Caption", "Image Caption"):
        set_fonts(styles[name], LATIN, SONG, 9, colour="222222")
        spacing(styles[name], 2, 6, 1.18)
        styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        styles[name].paragraph_format.keep_together = True
        enable_cjk_spacing(styles[name].element.get_or_add_pPr())
    styles["Table Caption"].paragraph_format.keep_with_next = True
    styles["Table Caption"].paragraph_format.space_before = Pt(6.5)
    styles["Table Caption"].paragraph_format.space_after = Pt(2.5)
    styles["Image Caption"].paragraph_format.space_before = Pt(2)
    styles["Image Caption"].paragraph_format.space_after = Pt(5)
    for name in ("Captioned Figure", "Figure"):
        spacing(styles[name], 4, 1.5, 1.0, keep=True)
        styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_fonts(styles["Source Code"], MONO, SONG, 7.5, colour="1F1F1F")
    spacing(styles["Source Code"], 0, 0, 1.12)
    styles["Source Code"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    properties = styles["Source Code"].element.get_or_add_pPr()
    shade = OxmlElement("w:shd")
    for attribute, value in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", "F5F5F5")):
        shade.set(qn(attribute), value)
    properties.append(shade)
    set_fonts(styles["Verbatim Char"], MONO, SONG, 9)
    set_fonts(styles["Hyperlink"], LATIN, SONG, 10.5, colour="1A4E8A")
    styles["Hyperlink"].font.size = None
    cover = {"CoverLogo": (LATIN, SONG, 10.5, False, 81, 32, "000000"),
             "CoverName": (LATIN, HEI, 16, True, 0, 7, "000000"),
             "CoverTitle": (LATIN, SONG, 16, False, 0, 6, "000000"),
             "CoverInfo": (LATIN, SONG, 16, False, 0, 8, "000000"),
             "Keywords": (LATIN, SONG, 9.5, False, 8, 6, "1A1A1A"),
             "ContentsTitle": (SANS, HEI, 15.5, True, 8, 10, "141414"),
             "Centered": (LATIN, SONG, 10.5, False, 2, 8, "1A1A1A"),
             "Glossary": (LATIN, SONG, 8.5, False, 0, 10, "555555"),
             "References": (LATIN, SONG, 8.8, False, 0, 2.5, "1A1A1A")}
    for name, (latin, east, size, bold, before, after, colour) in cover.items():
        style = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = styles["Normal"]
        set_fonts(style, latin, east, size, bold=bold, colour=colour)
        spacing(style, before, after, 1.24 if name != "References" else 1.2)
        if name in COVER_LEADING:                      # fixed line heights, whatever the mix of faces in a line
            style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            style.paragraph_format.line_spacing = Pt(COVER_LEADING[name])
            style.paragraph_format.left_indent = style.paragraph_format.right_indent = Mm(2)
        centred = name == "Centered" or name.startswith("Cover")
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if centred else WD_ALIGN_PARAGRAPH.LEFT
        enable_cjk_spacing(style.element.get_or_add_pPr())
    styles["References"].paragraph_format.left_indent = Mm(7.5)
    styles["References"].paragraph_format.first_line_indent = Mm(-7.5)
    styles["References"].paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    styles["References"].paragraph_format.line_spacing = Pt(11.5)
    section = doc.sections[0]
    section.orientation, section.page_width, section.page_height = WD_ORIENT.PORTRAIT, Mm(210), Mm(297)
    section.left_margin = section.right_margin = Mm(20)
    section.top_margin, section.bottom_margin = Mm(19), Mm(19)
    section.header_distance, section.footer_distance = Mm(10), Mm(10)
    section.different_first_page_header_footer = True
    header = section.header.paragraphs[0]
    header.text = f"{T['header']}\tJiale Guo"
    header.paragraph_format.tab_stops.add_tab_stop(Mm(170), alignment=2)
    header.paragraph_format.space_after = Pt(2)
    hppr = header._p.get_or_add_pPr()
    hpbd = OxmlElement("w:pBdr")
    hb = OxmlElement("w:bottom")
    for attribute, value in (("w:val", "single"), ("w:sz", "4"), ("w:space", "4"), ("w:color", "CCCCCC")):
        hb.set(qn(attribute), value)
    hpbd.append(hb)
    hppr.append(hpbd)
    for run in header.runs:
        run.font.name, run.font.size, run.font.color.rgb = LATIN, Pt(8.5), RGBColor(0x66, 0x66, 0x66)
        rpr = run._r.get_or_add_rPr()
        rf = OxmlElement("w:rFonts")
        for attribute, value in (("w:ascii", LATIN), ("w:hAnsi", LATIN), ("w:eastAsia", SONG)):
            rf.set(qn(attribute), value)
        rpr.insert(0, rf)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(footer, "PAGE")
    for run in footer.runs:
        run.font.name, run.font.size, run.font.color.rgb = LATIN, Pt(9), RGBColor(0x55, 0x55, 0x55)
    first = section.first_page_footer.paragraphs[0]                # the cover is page 1 and says so; it has no header
    first.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(first, "PAGE")
    for run in first.runs:
        run.font.name, run.font.size, run.font.color.rgb = SANS, Pt(9), RGBColor(0, 0, 0)
    doc.save(path)


# ------------------------------------------------------------------------------------- after pandoc
def border(parent, edge: str, size: int, colour: str = "222222") -> None:
    element = OxmlElement(f"w:{edge}")
    for attribute, value in (("w:val", "single" if size else "nil"), ("w:sz", str(size)), ("w:space", "0"),
                             ("w:color", colour)):
        element.set(qn(attribute), value)
    parent.append(element)


# Explicit full-width (170 mm) column layouts matched by (ncols, col0_header, col1_header).
TABLE_LAYOUTS: dict[str, dict[tuple[int, str, str], tuple[list[float], float]]] = {
    "en": {
        (5, "Work", "Images"): ([27, 37, 40, 41, 25], 8.5),
        (4, "Requirement", "Module"): ([42, 32, 56, 40], 8.5),
        (3, "Item", "Shenzhen"): ([40, 65, 65], 9.0),
        (3, "Indicator", "Column"): ([32, 30, 108], 9.0),
        (3, "Dimension", "Name in the prompt"): ([34, 36, 100], 9.0),
        (3, "Tool", "Version"): ([56, 34, 80], 8.5),
        (5, "Use case", "Precondition"): ([26, 39, 39, 33, 33], 8.5),
        (5, "Column", "Type"): ([42, 18, 34, 31, 45], 8.5),
        (7, "Indicator", "Mean"): ([32, 19, 19, 19, 19, 18, 44], 9.0),
        (9, "Dimension", "r"): ([29, 11, 25, 16, 17, 18, 17, 18, 19], 8.5),
        (9, "Features (number)", "R²"): ([56, 13, 27, 13, 12.2, 12.2, 12.2, 12.2, 12.2], 8.5),
    },
    "zh": {
        (5, "工作", "图像"): ([27, 34, 38, 39, 32], 8.5),
        (4, "需求", "实现模块"): ([42, 32, 56, 40], 8.5),
        (3, "对照项", "深圳"): ([40, 65, 65], 9.0),
        (3, "指标", "列名"): ([28, 30, 112], 9.0),
        (3, "维度", "提示词里的名称"): ([26, 36, 108], 9.0),
        (3, "工具", "版本"): ([56, 34, 80], 8.5),
        (5, "用例", "前置条件"): ([30.5, 33.5, 35.5, 35.5, 35.0], 8.5),
        (5, "列", "类型"): ([42, 18, 34, 31, 45], 8.5),
        (7, "指标", "均值"): ([26, 20, 20, 20, 20, 18, 46], 9.0),
        (9, "维度", "r"): ([19, 12, 26, 18, 18, 17, 20, 20, 20], 8.5),
        (9, "特征（个数）", "R²"): ([56, 13, 27, 13, 12.2, 12.2, 12.2, 12.2, 12.2], 8.5),
    },
}


def set_cell_width_dxa(tc, dxa: int) -> None:
    tcpr = tc.get_or_add_tcPr()
    for old in tcpr.findall(qn("w:tcW")):
        tcpr.remove(old)
    tcw = OxmlElement("w:tcW")
    tcw.set(qn("w:w"), str(dxa))
    tcw.set(qn("w:type"), "dxa")
    tcpr.append(tcw)


def shade_cell(tc, fill: str) -> None:
    tcpr = tc.get_or_add_tcPr()
    for old in tcpr.findall(qn("w:shd")):
        tcpr.remove(old)
    shd = OxmlElement("w:shd")
    for attribute, value in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", fill)):
        shd.set(qn(attribute), value)
    tcpr.append(shd)


def polish(path: Path) -> None:
    """Three-line tables with fixed column widths, repeated headers, styled group rows and thesis prose polish."""
    doc = Document(path)
    mm_to_dxa = 56.6929
    full_w_dxa = round(170 * mm_to_dxa)

    for table in doc.tables:
        properties = table._tbl.tblPr
        caption = properties.find(qn("w:tblCaption"))
        if caption is not None and caption.get(qn("w:val")) == CONTENTS_TABLE:
            continue
        for tag in ("w:tblBorders", "w:tblStyle", "w:tblLook", "w:tblW", "w:tblLayout", "w:jc", "w:tblCellMar"):
            for old in properties.findall(qn(tag)):
                properties.remove(old)
        borders = OxmlElement("w:tblBorders")
        for edge, size in (("top", 10), ("left", 0), ("bottom", 10), ("right", 0), ("insideH", 0), ("insideV", 0)):
            border(borders, edge, size)
        properties.append(borders)
        width = OxmlElement("w:tblW")
        width.set(qn("w:w"), str(full_w_dxa))
        width.set(qn("w:type"), "dxa")
        properties.append(width)
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        properties.append(layout)
        alignment = OxmlElement("w:jc")
        alignment.set(qn("w:val"), "center")
        properties.append(alignment)
        margins = OxmlElement("w:tblCellMar")
        for edge, size in (("top", 30), ("left", 68), ("bottom", 30), ("right", 68)):
            element = OxmlElement(f"w:{edge}")
            element.set(qn("w:w"), str(size))
            element.set(qn("w:type"), "dxa")
            margins.append(element)
        properties.append(margins)

        rows = list(table.rows)
        ncols = len(rows[0].cells)
        key = (ncols, rows[0].cells[0].text.strip(), rows[0].cells[1].text.strip() if ncols > 1 else "")
        col_mms, font_pt = TABLE_LAYOUTS[LANG].get(key, ([170.0 / ncols] * ncols, 9.0))
        col_dxas = [round(w * mm_to_dxa) for w in col_mms]
        col_dxas[-1] += full_w_dxa - sum(col_dxas)

        # Rewrite tblGrid to exact fixed column widths
        for old_grid in table._tbl.findall(qn("w:tblGrid")):
            table._tbl.remove(old_grid)
        tbl_grid = OxmlElement("w:tblGrid")
        for dxa in col_dxas:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(dxa))
            tbl_grid.append(gc)
        table._tbl.insert(1, tbl_grid)

        compact = len(rows) <= 14 and len(table._tbl.xpath("string(.)")) / len(rows) < 160
        if LANG == "en" and key in {(5, "Work", "Images"), (4, "Requirement", "Module")}:
            compact = True  # Keep the comparison and requirements tables on one page each.
        if key in {(3, "工具", "版本"), (3, "Tool", "Version")}:
            compact = True  # Keep the three tool groups together.
        for index, row in enumerate(rows):
            row_properties = row._tr.get_or_add_trPr()
            if row_properties.find(qn("w:cantSplit")) is None:
                row_properties.append(OxmlElement("w:cantSplit"))
            if index == 0 and row_properties.find(qn("w:tblHeader")) is None:
                row_properties.append(OxmlElement("w:tblHeader"))
            texts = [cell.text.strip() for cell in row.cells]
            is_group = index > 0 and bool(texts[0]) and not any(texts[1:])
            if is_group:
                row.cells[0].merge(row.cells[-1])

            seen_tcs: list = []
            col_cursor = 0
            for cell in row.cells:
                if cell._tc in seen_tcs:
                    continue
                seen_tcs.append(cell._tc)
                tcpr = cell._tc.get_or_add_tcPr()
                span_el = tcpr.find(qn("w:gridSpan"))
                span = int(span_el.get(qn("w:val"))) if span_el is not None else 1
                cell_dxa = sum(col_dxas[col_cursor: col_cursor + span])
                col_cursor += span
                set_cell_width_dxa(cell._tc, cell_dxa)

                for old in tcpr.findall(qn("w:tcBorders")):
                    tcpr.remove(old)
                if index == 0:
                    cell_borders = OxmlElement("w:tcBorders")
                    border(cell_borders, "bottom", 6)
                    tcpr.append(cell_borders)
                elif is_group:
                    shade_cell(cell._tc, "F2F2F2")
                    if index > 1:
                        cell_borders = OxmlElement("w:tcBorders")
                        border(cell_borders, "top", 4, colour="CCCCCC")
                        tcpr.append(cell_borders)

                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_before = Pt(1.5 if is_group else 0)
                    paragraph.paragraph_format.space_after = Pt(1.5 if is_group else 0.5)
                    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
                    paragraph.paragraph_format.line_spacing = Pt(11.0 if font_pt <= 8.5 else 12.8)
                    paragraph.paragraph_format.first_line_indent = Mm(0)
                    if is_group or (compact and index < len(rows) - 1):
                        paragraph.paragraph_format.keep_with_next = True
                    if paragraph.alignment in (None, WD_ALIGN_PARAGRAPH.JUSTIFY):
                        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    # Extra breathing room before left-aligned 95% CI column adjacent to right-aligned r / R²
                    if not is_group and span == 1 and rows[0].cells[col_cursor - 1].text.strip() == T["interval"]:
                        paragraph.paragraph_format.left_indent = Pt(4)
                    for run in paragraph.runs:
                        if run.style is not None and run.style.name == "Verbatim Char":
                            run.font.size = Pt(7.8 if font_pt <= 8.5 else 8.2)
                        else:
                            run.font.size = Pt(font_pt)
                        if index == 0 or is_group:
                            run.font.bold = True

    # Pictures carry no side spacing. pandoc leaves distL and distR out, and LibreOffice then reserves 9 pt on
    # each side, which pushes a picture as wide as the text block past the right margin.
    for inline in doc.element.body.iter(qn("wp:inline")):
        inline.set("distL", "0")
        inline.set("distR", "0")

    # Body paragraph polish: 2-char Chinese first-line indent, list/code/cover adjustments, post-table spacing
    body_children = list(doc.element.body)
    after_table_paras: set = set()
    for i, child in enumerate(body_children[:-1]):
        if child.tag == qn("w:tbl") and body_children[i + 1].tag == qn("w:p"):
            after_table_paras.add(body_children[i + 1])

    cover_info_seen = False
    in_appendix = False
    for paragraph in doc.paragraphs:
        p = paragraph._p
        sname = paragraph.style.name
        text_stripped = paragraph.text.strip()
        ppr = p.find(qn("w:pPr"))
        has_num = ppr is not None and ppr.find(qn("w:numPr")) is not None
        has_drawing = bool(p.findall(".//" + qn("w:drawing")) or p.findall(".//" + qn("w:pict")))
        has_br = bool(p.findall(".//" + qn("w:br")))

        # Cover: the information lines stand apart from the title; bold Chinese labels are set in the sans face,
        # because the bold of the serif face is hardly heavier than its regular; the link is bold and light blue
        if sname.startswith("Cover"):
            if sname == "CoverInfo" and not cover_info_seen:
                cover_info_seen = True
                paragraph.paragraph_format.space_before = Pt(34)
            for run in paragraph.runs:
                if run.bold and LANG == "zh":
                    run._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), HEI)
            for r in p.iterfind(f".//{qn('w:hyperlink')}/{qn('w:r')}"):
                properties = r.get_or_add_rPr()
                for tag, value in (("w:b", None), ("w:color", "4F81BD")):
                    element = properties.find(qn(tag))
                    if element is None:
                        element = OxmlElement(tag)
                        properties.append(element)
                    if value:
                        element.set(qn("w:val"), value)
            continue

        # Keep both UML diagrams and their captions together without reducing image size.
        if sname == "Image Caption" and re.match(r"^(Figure|图) [78]([.]|\s)", text_stripped):
            paragraph.paragraph_format.line_spacing = 1.05
            paragraph.paragraph_format.space_after = Pt(4)

        # Keep the UX opening with the first interaction it describes.
        if sname == "First Paragraph" and text_stripped.startswith(("Users select data", "用户从 notebook")):
            paragraph.paragraph_format.keep_with_next = True

        # Related Work fills one page of its own
        if sname == "Heading 1" and re.match(r"2\s", text_stripped):
            paragraph.paragraph_format.page_break_before = True
            paragraph.paragraph_format.space_before = Pt(0)

        # The links and the user manual start on a fresh page
        if sname == "Heading 1" and text_stripped == T["appendix"]:
            paragraph.paragraph_format.page_break_before = True
            paragraph.paragraph_format.space_before = Pt(4)
            paragraph.paragraph_format.space_after = Pt(5)
            in_appendix = True
            continue

        # Post-table spacing so bottom border never hugs the following body paragraph (matches 6.5 pt above table)
        if p in after_table_paras and not sname.startswith("Heading"):
            paragraph.paragraph_format.space_before = Pt(6.5)

        # Standalone short all-bold lead-in labels stay unindented and bound to next block
        runs = [run for run in paragraph.runs if run.text.strip()]
        is_short_label = bool(runs) and len(text_stripped) <= 24 and all(run.bold for run in runs) and not has_num
        if is_short_label and sname in ("Normal", "Body Text", "First Paragraph", "Compact"):
            paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.space_before = Pt(3.5 if in_appendix else 6)
            paragraph.paragraph_format.space_after = Pt(1.5 if in_appendix else 2)
            paragraph.paragraph_format.first_line_indent = Mm(0)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            continue

        # List items: compact spacing, clean Chinese indent, left-align if containing a URL
        if has_num:
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(1)
            paragraph.paragraph_format.line_spacing = min(1.16 if in_appendix else 1.20, PROSE[LANG][1])
            ind = ppr.find(qn("w:ind"))
            if ind is None:
                ind = OxmlElement("w:ind")
                ppr.append(ind)
            ind.set(qn("w:left"), "340")
            ind.set(qn("w:hanging"), "220")
            for fragment, twentieths in TIGHTEN.items():
                if fragment in text_stripped:
                    tighten(paragraph, twentieths)
            if in_appendix:
                for run in paragraph.runs:
                    if run.style is None or run.style.name != "Verbatim Char":
                        run.font.size = Pt(9.5)
            if "http://" in text_stripped or "https://" in text_stripped:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            continue

        # Normal Chinese thesis prose paragraphs: 2-character first-line indent
        if sname in ("Body Text", "First Paragraph") and text_stripped and not has_drawing and not has_br:
            if in_appendix:
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.space_after = Pt(2)
                paragraph.paragraph_format.line_spacing = min(1.18, PROSE[LANG][1])
                for run in paragraph.runs:
                    if run.style is None or run.style.name != "Verbatim Char":
                        run.font.size = Pt(9.5)
            elif LANG == "zh":
                set_first_line_chars(paragraph, chars=200, twips=420)

    blocks = [paragraph for paragraph in doc.paragraphs if paragraph.style.name == "Source Code"]
    for idx, paragraph in enumerate(blocks):
        is_app_code = idx > 0  # the first code block is the prompt in 4.4; the other follows the links at the end
        paragraph.paragraph_format.space_before = Pt(2 if is_app_code else 2.5)
        paragraph.paragraph_format.space_after = Pt(3 if is_app_code else 5.5)
        paragraph.paragraph_format.line_spacing = 1.06 if is_app_code else 1.12
        paragraph.paragraph_format.left_indent = paragraph.paragraph_format.right_indent = Mm(2)
        paragraph.paragraph_format.keep_together = True
        for run in paragraph.runs:
            run.font.size = Pt(7.1 if is_app_code else 7.4)

    core = doc.core_properties
    core.title = T["title"]
    core.author = core.last_modified_by = "Jiale Guo"
    core.subject, core.keywords, core.comments = "054183 GeoInformatics Project, Politecnico di Milano", "", ""
    core.created = core.modified = datetime.now(timezone.utc).replace(microsecond=0)
    doc.save(path)


def to_docx(markdown: str, name: str) -> Path:
    source = BUILD / f"{name}.md"
    source.write_text(markdown)
    out = BUILD / f"{name}.docx"
    subprocess.run(["pandoc", str(source), "-f", "markdown+pipe_tables+raw_attribute+fenced_divs+bracketed_spans-auto_identifiers",
                    "-t", "docx", "--reference-doc", str(BUILD / "reference.docx"), "--resource-path", str(BUILD / "img"),
                    "--wrap=none", "-o", str(out)], check=True)
    polish(out)
    return out


MAC_FONTS = ["/System/Library/Fonts/Supplemental/Songti.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
             "/System/Library/Fonts/STHeiti Light.ttc", "/System/Library/Fonts/Menlo.ttc",
             *[f"/System/Library/Fonts/Supplemental/{name}{style}.ttf" for name in ("Times New Roman", "Arial")
               for style in ("", " Bold", " Italic", " Bold Italic")]]


def office_profile() -> Path:
    """A LibreOffice profile of its own for the build. Headless LibreOffice on macOS does not see the
    system fonts, so the fonts of the document are linked into the profile."""
    profile = BUILD / "office_profile"
    fonts = profile / "user" / "fonts"
    fonts.mkdir(parents=True, exist_ok=True)
    for source in map(Path, MAC_FONTS):
        if source.exists() and not (fonts / source.name).exists():
            (fonts / source.name).symlink_to(source)
    return profile


def to_pdf(document: Path) -> Path:
    """Convert with LibreOffice. On a machine without it, PYRESTORE_PDF_CONVERTER names a command that is
    called as ``command <output folder> <document>`` and writes the PDF there (for example on another machine)."""
    converter = os.environ.get("PYRESTORE_PDF_CONVERTER")
    if converter:
        subprocess.run([converter, str(document.parent), str(document)], check=True, capture_output=True)
    else:
        subprocess.run(["soffice", f"-env:UserInstallation=file://{office_profile()}", "--headless", "--convert-to",
                        "pdf", "--outdir", str(document.parent), str(document)], check=True, capture_output=True)
    return document.with_suffix(".pdf")


def heading_pages(pdf: Path, titles: list[str]) -> dict[str, int]:
    """Page of each heading in the PDF: the first page after the contents where a line equals the title."""
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    pages = [[re.sub(r"\s+", "", line) for line in page.splitlines()] for page in text.split("\f")]
    found: dict[str, int] = {}
    start = 0
    for title in titles:
        wanted = re.sub(r"\s+", "", title)
        for number in range(start, len(pages)):
            if number >= 1 and wanted in pages[number]:        # page 1 is the cover; a contents line also has a page number
                found[title] = number + 1
                start = number
                break
    return found


STUDENT_NUMBER = os.environ.get("PYRESTORE_STUDENT_ID", "").strip()


def student_number(text: str) -> str:
    """The copy handed in names the student number on the cover. The number is given when the report is built,
    with PYRESTORE_STUDENT_ID, and that copy (``*_submission``) is never published."""
    if not STUDENT_NUMBER:
        return text
    if PUBLISH:
        raise SystemExit("a report with the student number is not copied to docs/; build it without --publish")
    line = f"{T['student']}\n"
    if text.count(line) != 1:
        raise SystemExit(f"the cover has no line {T['student']!r}")
    return text.replace(line, f"{T['student']}{T['student_sep']}{STUDENT_NUMBER}\n")


def main() -> None:
    configure(language_argument(__doc__.splitlines()[0]))
    BUILD.mkdir(parents=True, exist_ok=True)
    images()
    reference(BUILD / "reference.docx")
    n = numbers()
    text = citations(student_number(SOURCE.read_text()))
    stem = f"{STEM}_submission" if STUDENT_NUMBER else STEM
    titles = [title for _, title in headings(text)]
    pages: dict[str, int] = {}
    for _ in range(3):                             # the contents need the page numbers of the previous pass
        markdown, used = resolve(text, n, pages)
        pdf = to_pdf(to_docx(markdown, stem))
        new = heading_pages(pdf, titles)
        if new == pages:
            break
        pages = new
    missing = [title for title in titles if title not in pages]
    if missing:
        raise SystemExit(f"headings not found in the PDF: {missing}")
    (BUILD / "numbers.json").write_text(json.dumps({k: n[k] for k in sorted(used)}, indent=1, ensure_ascii=False))
    publish(pdf)
    print("built", pdf.relative_to(ROOT), "and .docx;", len(used), "values inserted")


if __name__ == "__main__":
    main()
