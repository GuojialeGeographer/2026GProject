"""Build the static review page (docs/index.html) and docs/results/RESULTS.md.

The page lets a reader inspect the project without installing anything: report and slides,
the four executed notebooks as HTML, the interactive map, the main figures and the result tables.
It is published with GitHub Pages from the ``docs/`` folder.

Inputs are files already in ``docs/``: ``docs/results/*.csv`` (copied from the notebook 02/03 runs
and the frozen six-dimension spatial run), ``docs/figures/*`` and ``docs/notebooks/*.html``
(``jupyter nbconvert --to html --output-dir docs/notebooks notebooks/0*.ipynb``).

    uv run python scripts/build_review_site.py --tests 90 --coverage 78.53
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
RESULTS = DOCS / "results"
REPO = "https://github.com/GuojialeGeographer/2026GProject"
BLOB = f"{REPO}/blob/main"

PRS_LABELS = {
    "vlm_being_away": "Being-away",
    "vlm_coherence": "Coherence",
    "vlm_scope": "Scope",
    "vlm_fascination": "Fascination",
    "vlm_restorative_average": "Four-dimension mean",
}

FIGURES = [
    ("fig01_framework_overview.png",
     "Figure 1. Framework overview: manifest and task file in, one analysis-ready dataset out."),
    ("fig02_request_state.png", "Figure 2. VLM request, cache and failure-preservation states."),
    ("fig03_bpmn_process.png", "Figure 3. BPMN-style execution process."),
    ("fig04_data_model.png", "Figure 4. Domain and product data model."),
    ("fig05_module_uml.png", "Figure 5. UML module and dependency model."),
    ("fig06_run_sequence.png", "Figure 6. Python interaction sequence."),
    ("fig07_shenzhen_map_qgis.png", "Figure 7. QGIS maps of the PRS-11 four-dimension mean and the six-dimension "
     "Beautiful score at 465 Shenzhen locations (fixed 0-1 scale, EPSG:32649)."),
    ("fig08_cross_task_agreement.png", "Figure 8. Field-level Pearson correlations (95% CI) with human references."),
    ("fig09_sixdim_calibration.png", "Figure 9. Calibration of six-dimension predictions against human ratings."),
    ("fig10_software_in_use.jpg", "Figure 10. The software in use: executed notebook 02 and the interactive map."),
]

NOTEBOOKS = [
    ("01_single_scene_demo", "01 Single-scene demonstration (offline, 12 Barcelona records)"),
    ("02_case_a_shenzhen", "02 Shenzhen PRS-11 case: validation, CV summary, spatial screening, ML benchmark"),
    ("03_add_a_task", "03 Adding a task: offline replay of the six-dimension task"),
    ("04_case_b_renewal", "04 Paired-scene renewal mechanics (synthetic pairs)"),
]


def _intervals(low: pd.Series, high: pd.Series) -> list[str]:
    return [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(low, high, strict=True)]


def _prs_table() -> pd.DataFrame:
    report = pd.read_csv(RESULTS / "prs11_validation_report.csv")
    table = pd.DataFrame(
        {
            "PRS field": report["target"].map(PRS_LABELS),
            "Pearson r": report["pearson_r"].map("{:.3f}".format),
            "95% CI": _intervals(report["pearson_ci_low"], report["pearson_ci_high"]),
            "Spearman rho": report["spearman_rho"].map("{:.3f}".format),
            "MAE": report["mae"].map("{:.3f}".format),
            "Mean bias": report["mean_bias"].map("{:+.3f}".format),
            "n": report["n"],
        }
    )
    return table


def _sixdim_table() -> pd.DataFrame:
    report = pd.read_csv(RESULTS / "sixdim_validation_report.csv")
    return pd.DataFrame(
        {
            "Dimension": report["target"].str.removeprefix("vlm_").str.title(),
            "Pearson r": report["pearson_r"].map("{:.3f}".format),
            "95% CI": _intervals(report["pearson_ci_low"], report["pearson_ci_high"]),
            "Mean bias": report["mean_bias"].map("{:+.3f}".format),
            "Distinct predicted values": report["predicted_unique_values"],
            "n": report["n"],
        }
    )


def _ml_table() -> pd.DataFrame:
    bench = pd.read_csv(RESULTS / "prs11_ml_benchmark.csv")
    return pd.DataFrame(
        {
            "Feature set": bench["feature_set"],
            "Features": bench["n_features"],
            "Out-of-block R²": bench["r2_out_of_block"].map("{:.3f}".format),
            "RMSE": bench["rmse"].map("{:.3f}".format),
            "Pearson r": bench["pearson_r"].map("{:.3f}".format),
            "Per-block R² range": [
                f"{a:.3f} to {b:.3f}" for a, b in zip(bench["r2_block_min"], bench["r2_block_max"], strict=True)
            ],
        }
    )


RESULT_FILES = [
    ("prs11_validation_report.csv", "PRS-11 agreement and calibration (one row per target)"),
    ("prs11_ml_benchmark.csv", "Spatial-block ridge benchmark"),
    ("prs11_spatial_stats.csv", "PRS-11 global Moran's I and local screening counts"),
    ("prs11_quality_report.csv", "Input, coordinate and analyzer coverage counts"),
    ("prs11_provenance.csv", "Task, model, prompt, request and execution metadata"),
    ("sixdim_validation_report.csv", "Six-dimension agreement and calibration"),
    ("sixdim_spatial_stats.csv", "Six-dimension Beautiful: global Moran's I and local screening counts"),
]


def _spatial_table() -> pd.DataFrame:
    prs = pd.read_csv(RESULTS / "prs11_spatial_stats.csv").iloc[0]
    six = pd.read_csv(RESULTS / "sixdim_spatial_stats.csv").iloc[0]
    return pd.DataFrame(
        [
            {"Score": "PRS-11 four-dimension mean", "n": int(prs["n_valid"]), "k": int(prs["k"]),
             "Global Moran's I": f"{prs['global_moran_i']:.3f}", "Permutation p": f"{prs['global_moran_p']:.3f}",
             "Low-Low at two-sided p < 0.05 (unadjusted)": int(prs["n_low_low_unadjusted"]),
             "Low-Low after BH-FDR": int(prs["n_candidate_low_clusters"])},
            {"Score": "Six-dimension Beautiful", "n": int(six["n"]), "k": int(six["k"]),
             "Global Moran's I": f"{six['global_moran_i']:.3f}", "Permutation p": f"{six['global_moran_p']:.3f}",
             "Low-Low at two-sided p < 0.05 (unadjusted)": int(six["n_low_low_unadjusted"]),
             "Low-Low after BH-FDR": int(six["n_candidate_low_clusters"])},
        ]
    )


def _md_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def _html_table(frame: pd.DataFrame) -> str:
    return frame.to_html(index=False, border=0, classes="data", escape=True)


def build(tests: int, coverage: str) -> None:
    prs, six, ml, spatial = _prs_table(), _sixdim_table(), _ml_table(), _spatial_table()

    md = [
        "# PyRestore — key results",
        "",
        "All numbers below are read from the CSV files in this folder. They are produced by notebooks 02",
        "and 03 (and, for the six-dimension spatial statistics, by the frozen submission run).",
        "",
        "## Table A. PRS-11 agreement with human ratings (465 Shenzhen captures)",
        "",
        _md_table(prs),
        "",
        "## Table B. Spatial-block ridge benchmark (five longitude blocks, leave-one-block-out)",
        "",
        "Target: human PRS-11 mean. Five longitude blocks of 93 captures with no buffer between them,",
        "so captures near a block boundary can have close neighbours in the training blocks.",
        "A demonstration that the output table feeds a downstream model, not a new perception model.",
        "",
        _md_table(ml),
        "",
        "## Table C. Six-dimension agreement with human ratings",
        "",
        _md_table(six),
        "",
        "## Table D. Spatial autocorrelation and local screening (k = 8)",
        "",
        _md_table(spatial),
        "",
        "Files:",
        "",
        *[f"- [`{name}`]({name}): {text}" for name, text in RESULT_FILES],
        "",
    ]
    (RESULTS / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")

    figure_html = "\n".join(
        f'<figure><a href="figures/{name}"><img src="figures/{name}" alt="{html.escape(caption)}" loading="lazy"></a>'
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        for name, caption in FIGURES
    )
    notebook_html = "\n".join(
        f'<li><a href="notebooks/{stem}.html">{html.escape(title)}</a> '
        f'(<a href="{BLOB}/notebooks/{stem}.ipynb">.ipynb</a>)</li>'
        for stem, title in NOTEBOOKS
    )
    results_html = "\n".join(
        f'<li><a href="results/{name}">{name}</a> — {html.escape(text)}</li>' for name, text in RESULT_FILES
    )
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyRestore — review page</title>
<style>
 body {{ font-family: Georgia, 'Times New Roman', serif; max-width: 1080px; margin: 2rem auto; padding: 0 1.2rem;
        color: #1f2933; line-height: 1.5; }}
 h1 {{ margin-bottom: .2rem; }} h2 {{ border-bottom: 1px solid #d0d7de; padding-bottom: .2rem; margin-top: 2.2rem; }}
 .lead {{ font-size: 1.1rem; color: #3e4c59; }}
 table.data {{ border-collapse: collapse; margin: .6rem 0 1.2rem; font-size: .92rem; }}
 table.data th {{ border-top: 2px solid #333; border-bottom: 1px solid #333; padding: .3rem .7rem; text-align: left; }}
 table.data td {{ padding: .25rem .7rem; }} table.data tr:last-child td {{ border-bottom: 2px solid #333; }}
 .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 1.2rem; }}
 figure {{ margin: 0; }} figure img {{ width: 100%; border: 1px solid #d0d7de; }}
 figcaption {{ font-size: .88rem; color: #52606d; }}
 .note {{ background: #f5f7fa; border-left: 4px solid #9aa5b1; padding: .6rem .9rem; }}
 code {{ background: #f0f2f5; padding: 0 .25rem; }}
</style>
</head>
<body>
<h1>PyRestore</h1>
<p class="lead">A configurable Python framework that turns georeferenced street-view images into one
analysis-ready dataset joining computer-vision scene composition and vision-language-model perception
scores, demonstrated on urban restorative quality (PRS-11) at 465 Shenzhen locations.</p>
<p>GeoInformatics Project, Politecnico di Milano, 2025/26 · Registered title: <em>Python toolbox for urban
restorative quality assessment from street-view imagery</em> · Source code:
<a href="{REPO}">{REPO}</a></p>
<h2>What comes from where</h2>
<ul>
<li><strong>Ma and Kwan (2026):</strong> the Shenzhen street-view images (supplied to the author, not
redistributed), the human PRS-11 and six-dimension ratings, and the CV columns. GVI, SVF and the colour/edge
descriptors are the segmentation shares and descriptors in their <code>ground_truth.csv</code>; enclosure is
derived here as building + wall + fence share.</li>
<li><strong>This project:</strong> the coordinate matching of 465 records to the image export, the VLM scores
(gpt-5.4-mini), the validation tables, the spatial statistics and the spatial-block benchmark. The PRS-11 VLM
scores come from a historical run under an earlier request contract: the recorded prompt hash
<code>35128c8cfbadece8</code> matches neither hash of the current <code>tasks/prs11.yaml</code>
(provenance: <code>precomputed_contract_match = False</code>). They are replayed, not re-generated.</li>
<li><strong>Synthetic:</strong> notebook 04 uses four generated solid-colour image pairs, a stand-in CV function
and one preset model reply. Its metric table is not a validation.</li>
</ul>

<h2>Documents</h2>
<ul>
<li><a href="{BLOB}/Jiale_Guo_Report.pdf">Project report (PDF)</a></li>
<li><a href="{BLOB}/Jiale_Guo_Presentation.pdf">Presentation, 10 slides (PDF)</a></li>
<li><a href="{BLOB}/USER_MANUAL.md">User Manual</a> · <a href="{BLOB}/README.md">README</a> ·
<a href="{BLOB}/docs/REQUIREMENTS.md">Requirements</a> · <a href="{BLOB}/docs/ARCHITECTURE.md">Architecture</a> ·
<a href="{BLOB}/data/README.md">Data sources and licences</a></li>
</ul>

<h2>Executed notebooks (no installation needed)</h2>
<p>Each notebook was run end to end with <code>scripts/run_notebooks.py</code> and exported with all outputs.</p>
<ul>
{notebook_html}
</ul>

<h2>Interactive map</h2>
<p><a href="figures/screening_map.html">screening_map.html</a> — PRS-11 four-dimension mean at 465 locations on a
fixed 0–1 colour scale. Click a point for its capture ID, score, LISA quadrant and FDR-adjusted pseudo-p.
The map needs an internet connection: the base map (© OpenStreetMap contributors) and the Leaflet library are
loaded online.</p>

<h2>Key results</h2>
<h3>PRS-11 agreement with human ratings</h3>
{_html_table(prs)}
<h3>Downstream machine learning: spatial-block ridge benchmark</h3>
<p>Target: human PRS-11 mean; five longitude blocks of 93 captures, leave-one-block-out, with no buffer between
blocks, so captures near a block boundary can have close neighbours in the training blocks. This shows that the
output table can be passed straight to scikit-learn; it is not a new perception model.</p>
{_html_table(ml)}
<h3>Six-dimension agreement with human ratings</h3>
{_html_table(six)}
<h3>Spatial autocorrelation and local screening (k = 8 nearest neighbours)</h3>
{_html_table(spatial)}
<p>Every table above is read from these CSV files (summary: <a href="results/RESULTS.md">RESULTS.md</a>):</p>
<ul>
{results_html}
</ul>

<h2>Figures</h2>
<div class="grid">
{figure_html}
</div>

<h2>Software quality</h2>
<p><a href="{REPO}/actions/workflows/tests.yml"><img src="{REPO}/actions/workflows/tests.yml/badge.svg"
alt="tests workflow status"></a></p>
<ul>
<li>{tests} offline automated tests pass; combined statement and branch coverage {coverage}% (gate: 75%).</li>
<li>Ruff static checks clean on the package, tests, scripts and notebooks.</li>
<li>CI on Python 3.10, 3.12 and 3.14 runs the tests and executes all four notebooks from the repository root and
from <code>notebooks/</code>.</li>
<li>Exact dependency versions are locked in <code>uv.lock</code>.</li>
</ul>

<h2>Data note</h2>
<p class="note">The human reference ratings for Shenzhen are public (Ma and Kwan, <em>Scientific Reports</em>, 2026).
The street-view images were supplied by the dataset authors and are not redistributed; the repository ships the
derived numeric tables, so every number on this page can be recomputed without the images. The dataset author
(H. Ma) shared the data with permission to use and redistribute the derived tables (personal communication, 2026).</p>
</body>
</html>
"""
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tests", type=int, required=True, help="number of passing tests")
    parser.add_argument("--coverage", required=True, help="total coverage percentage, e.g. 78.53")
    args = parser.parse_args()
    build(args.tests, args.coverage)
    print(f"wrote {DOCS / 'index.html'} and {RESULTS / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
