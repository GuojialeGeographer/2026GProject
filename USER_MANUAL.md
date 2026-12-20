# PyRestore User Manual

## 1. Installation

```bash
uv sync --extra dev --frozen
uv run pytest --cov
# Optional live SegFormer extraction:
uv sync --extra dev --extra cv --frozen
```

Requirements: Python ≥ 3.10. Core dependencies (pandas, GeoPandas, folium, esda, openai, …)
install automatically. Live VLM scoring needs an OpenAI-compatible endpoint. The `dev` extra
also installs scikit-learn for the modelling cell of notebook 02 (`--extra ml` installs it alone).

### 1.1 Where to run from

Run Python commands from the **repository root** (the folder with `pyproject.toml`). Paths such as
`tasks/prs11.yaml` and `data/demo/manifest.csv` in this manual are relative to it. The notebooks
are the exception: their first cell finds the repository root and changes into it, so they work
whether Jupyter was started in the root or in `notebooks/`.

### 1.2 Opening the notebooks

The notebooks are saved with the kernel name `pyrestore-gip`. Register the project environment
under that name once:

```bash
uv run python -m ipykernel install --user --name pyrestore-gip --display-name "Python 3 (PyRestore GIP)"
```

Then open `notebooks/01_single_scene_demo.ipynb` … `04_case_b_renewal.ipynb` in JupyterLab or VS
Code and choose that kernel (or any kernel that uses this project's `.venv`). To execute all four
without a front end:

```bash
uv run python scripts/run_notebooks.py                 # from the repository root
uv run python scripts/run_notebooks.py --cwd notebooks # same, as if started in notebooks/
```

Executed copies with all outputs are also published as HTML under `docs/notebooks/`.

## 2. Credentials

Copy `.env.example` to `.env` and fill in:

```
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1     # any OpenAI-compatible endpoint
```

Credentials are read at call time from the environment (`.env` in the working directory is
honoured). They must never be written into config files, notebooks or committed files.

Live transmission also requires an explicit runtime acknowledgement:

```yaml
vlm:
  allow_remote_images: true  # only after privacy, licence and provider-term review
```

## 3. Inputs

### 3.1 Image manifest (single-scene tasks)

One row per capture. Required columns: `site_id, capture_id, image_path, lon, lat`.
Optional provenance: `captured_at, heading, camera, source, licence` (never inferred from
pixels or filenames). Four-column manifests (`image, image_path, lon, lat`) are adapted
automatically, with `image` used as both `site_id` and `capture_id`; precomputed CV/VLM tables
keyed by an `image` column are also accepted — `capture_id` is the contract column, `image` its
recognised alias. Example:

```csv
site_id,capture_id,image_path,lon,lat,captured_at,heading,source,licence
SZ-01,SZ-01-2022,images/sz01_2022.png,114.05229,22.62006,2022-11,270,baidu,restricted
```

`image_path` may be absolute or relative. A relative path resolves against the **manifest CSV's
own directory**, not the current working directory — the recommended layout is one data folder
holding both the manifest and an `images/` subfolder, as in `data/demo/manifest.csv` +
`data/demo/images/`. Passing a DataFrame instead of a CSV path resolves relative paths against
the current working directory.

**Image existence check (`check_files`).** By default `load_manifest` and `run_task` check that
every `image_path` exists and stop with `Manifest references N missing image(s)` otherwise. When
you replay precomputed CV/VLM tables without having the images — the two Shenzhen cases in this
repository ship no imagery — pass `check_files=False`:

```python
from pyrestore import run_task

run_task("data/shenzhen_prs11/manifest.csv", "tasks/prs11.yaml",
         {"vlm": {"offline": True}},
         cv_features="data/shenzhen_prs11/cv_features.csv",
         vlm_scores="data/shenzhen_prs11/vlm_scores.csv",
         reference="data/shenzhen_prs11/reference.csv",
         check_files=False, out_dir="outputs/shenzhen_prs11")
```

Keep the default (`True`) for live runs: a live analyzer needs the pixels.

### 3.2 Pair table (paired-scene tasks)

Either derive pairs with `pyrestore.make_pairs("m.csv")` or supply a table with columns
`pair_id, site_id, before_capture_id, after_capture_id, before_image_path,
after_image_path, before_lon, before_lat, after_lon, after_lat`. Relative paths are resolved from
the pair CSV location. Rows that fail the recomputed comparability audit (distance / heading / capture-date
rules) remain in the table with `comparability_status='excluded'` and an `exclusion_reason`;
`run_task` processes only `ok` pairs and reports the excluded count in `provenance.csv`.

## 4. Task definitions

A task is a YAML file under `tasks/` plus a prompt template under `tasks/prompts/`. Fields:

| Key | Meaning |
|---|---|
| `id`, `version` | identity recorded in every provenance row |
| `input_signature` | `single_scene` or `paired_scene` |
| `prompt.template`, `prompt.temperature` | template path; `temperature: null` omits the sampling parameter (some reasoning models reject it) |
| `output_fields` | `score` (0–1), bounded `number`, `string`, `category`, or `list` with optional item category/options |
| `derived_fields` | `mean`/`sum` over declared fields |
| `validation` | `reference` CSV + `mapping` (continuous) or label columns (classification); `null` keeps runs `not_validated` |
| `pair_contract` | paired tasks: `max_distance_m`, `max_heading_diff_deg`, `require_captured_at` |
| `cv_change.delta_columns` | paired tasks: CV columns that get a `_delta` (after − before) |
| `spatial` | `value_field`, `screening`, `k`, `p_threshold`, `p_adjust: fdr_bh` |

Copy an existing task as a starting point; validate edits by re-running the demo.

## 5. Running

PyRestore intentionally exposes a Python API rather than a separate command-line interface. The
notebooks are the primary executable walkthroughs. A direct Python run is:

```python
from pyrestore import make_pairs, run_task

result = run_task(
    source,
    "tasks/prs11.yaml",
    "config.yaml",
    labels="labels.csv",
    reference="human_prs.csv",
)

pairs = make_pairs("manifest.csv")
pairs.to_csv("pairs.csv", index=False)
```

`run_task` parameters:

| Parameter | Required | Meaning |
|---|---|---|
| `source` | yes | manifest CSV/DataFrame (single-scene) or pair table CSV/DataFrame (paired-scene) |
| `task` | yes | task YAML path or loaded dict |
| `config` | no | config YAML path, dict, or `None` for defaults (§4 of `pyrestore/config.py`) |
| `cv_features`, `vlm_scores` | no | precomputed analyzer tables for an offline/reproduced run; omit both to call the live CV/VLM analyzers |
| `labels` | no | human labels attached to the indicator table as `human_*` columns |
| `reference` | no | human continuous reference values for correlation validation (single-scene tasks) |
| `check_files` | no | `True` (default) requires every image file to exist; `False` for replays from precomputed tables without images |
| `make_map` | no | `True` (default) runs LISA screening and writes the HTML map when the task declares `spatial` |
| `out_dir` | no | output directory; defaults to `<config output.dir>/<task_id>`, i.e. `outputs/<task_id>/` |

`reference`/`labels` are only consulted when the task YAML declares a `validation` block (§4);
otherwise the run is reported `not_validated` regardless of what is passed.

Offline/reproduced runs pass `cv_features=` and/or `vlm_scores=` tables carrying the analyzer
contract and provenance columns. Standalone validation and map functions remain importable from
`pyrestore.validate` and `pyrestore.map` for notebook use.

## 6. Outputs (identical for every task)

Every file below is written under one run directory: `out_dir` if you passed it, otherwise
`outputs/<task_id>/` relative to the current working directory (for example
`outputs/restorative_quality_prs11/`). A run first writes to a temporary staging directory next
to that path and only replaces the published one on success, so a failed run never corrupts the
previous result.

| File | Content |
|---|---|
| `observations.csv` | manifest, or all candidate pairs incl. excluded ones; portable image paths + SHA-256 |
| `cv_features.csv`, `vlm_scores.csv` | per-capture / per-pair analyzer outputs with `*_status` |
| `indicators.gpkg`, `indicators.csv` | analysis-ready dataset (EPSG:4326 points) |
| `quality_report.csv` | counts: inputs, valid coordinates, per-analyzer success/error, labelled rows |
| `validation_report.csv` | target status, reference type, overlap; continuous targets: Pearson r with p and 95% CI, Spearman ρ, and calibration (predicted/reference mean, SD and range, distinct predicted values, MAE, mean bias); classification: selective + overall metrics, missing/invalid/abstention counts. Only records with `vlm_status = ok` are compared |
| `provenance.csv` | actual source model/hash, current task/request hashes, contract-match flag, analyzer modes (`live`, `precomputed`, `injected`), data status, counts and validation status |
| `screening_map.html`, `spatial_stats.csv` | LISA screening map + global Moran's I with permutation p |
| `run_manifest.json` | file set from the latest successful staged run; used to remove stale products |

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Manifest references N missing image(s)` | the images are not on disk; for a replay from precomputed tables pass `check_files=False` (§3.1), otherwise fix `image_path` (relative to the manifest CSV) |
| `FileNotFoundError: Task definition not found` | the task path is relative to the current directory; run from the repository root (§1.1) or pass an absolute path |
| Jupyter: kernel `pyrestore-gip` not found | register it once (§1.2) or pick any kernel that uses this project's `.venv` |
| `ModuleNotFoundError: sklearn` in notebook 02 | `uv sync --extra dev --frozen` (or `--extra ml`) |
| `Precomputed ... has N row(s) with an empty 'vlm_status'` | every analyzer row must say `ok` or `error`; fill the status column |
| `OPENAI_API_KEY not set` | create `.env` (see §2) or export the variable |
| `Remote image transmission is disabled` | review privacy/licence/provider terms, then explicitly set `vlm.allow_remote_images: true` |
| `precomputed_contract_match=false` | scores were produced by a different task/request hash; use source provenance or regenerate them |
| `offline mode: no cached VLM response` | the config sets `vlm.offline: true` but no cached response exists for (image, task, model, prompt) — run live once or supply precomputed tables |
| rows with `vlm_status='error'` | inspect `vlm_error` (schema violations, network); fix and re-run — cached successes are reused |
| `Task ... declares a reference but no validation.mapping` | add the `validation.mapping` (continuous) or label columns (classification) to the task YAML |
| `too few valid ... values for LISA screening` | fewer valid values than `spatial.k`; lower `k` or score more images |
| SegFormer import error | `pip install -e ".[cv]"`, or pass precomputed CV tables |
| slow VLM runs / proxy drops | images are auto-downscaled (`vlm.max_image_px`); the SQLite cache makes re-runs free |

## 8. Interpretation limits (read before publishing results)

- VLM outputs are schema-constrained **interpretations**; validate against a task-appropriate
  reference before quoting any accuracy.
- State the reference type and target status: `no_overlap`, `constant_input` and
  `partially_validated` are not equivalent to `validated`.
- LISA clusters are screening candidates for follow-up investigation.
- Renewal detection needs genuine temporal evidence; a single image can never support that claim.
