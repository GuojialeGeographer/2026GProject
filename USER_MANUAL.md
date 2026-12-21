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
  offline: false             # default; config/submission.yaml sets true for offline replays
  allow_remote_images: true  # only after privacy, licence and provider-term review
```

### 2.1 What a live run needs

A live run (no precomputed tables) needs all of the following; none of them ships with this
repository:

1. **Authorised images.** Street-view images you may send to the provider, on disk, and a manifest
   pointing to them (§3.1). The shipped data cannot be used: `data/demo/images/` holds flat-colour
   placeholders, and the Shenzhen manifests point to the author's local export, which is not
   redistributed.
2. **CV channel.** The optional extra (`uv sync --extra dev --extra cv --frozen`, which installs
   PyTorch and Transformers and downloads the SegFormer weights on first use), or a precomputed
   `cv_features` table.
3. **Credentials.** `OPENAI_API_KEY` and, for a non-OpenAI endpoint, `OPENAI_BASE_URL` (§2).
4. **Switches.** `vlm.offline: false` and `vlm.allow_remote_images: true`.

```python
from pyrestore import run_task

result = run_task(
    "my_images/manifest.csv",
    "tasks/prs11.yaml",
    {"vlm": {"offline": False, "allow_remote_images": True,
             "cache_db": "cache/my_prs11.sqlite"}},
    out_dir="outputs/my_prs11_live",
)
```

**Cost and cache.** A cache hit sends no request. Every image (or image pair) without a cached
response needs at least one provider request, which may be billed. A transport error, an
unparseable reply or a schema violation triggers another attempt; `vlm.max_retries` (default 3) is
the total number of PyRestore attempts per record. The OpenAI SDK may also retry some connection
and rate-limit errors on its own, so the provider's usage log, not the image count, is the record
of what was billed. Only responses that pass the task's schema check are written to the SQLite
file `vlm.cache_db`, keyed by image content, task, model and request settings (prompt hash,
provider ID, image size, JPEG quality, token limit). A hit returns the stored JSON without checking
it again, so do not edit the cache file by hand. A re-run with identical inputs reuses the stored
responses without new requests; changing the prompt, model or any of these settings, or deleting
the cache file, triggers new requests. The cache does not make the first model call deterministic.

`data/live_smoke/` holds two template manifests and no images. Both point to the git-ignored
folder `data/live_smoke/your_authorised_images/`; without your own images there, a run stops at
the missing-image check before any credential is read (`data/live_smoke/README.md`). The
`allow_remote_images` switch guards the built-in client only; a client passed as `vlm_client=` is
not checked.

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
the pair CSV location. `make_pairs` computes the heading difference from the manifest headings. For a
supplied pair table, the audit recomputes distance and date order but takes the heading difference
from its `heading_diff_deg` column and only checks it against the threshold (a blank value is not
checked). Rows that fail the comparability audit (distance / heading / capture-date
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
notebooks are the primary executable walkthroughs. A direct Python run that works on a fresh clone (offline replay with validation):

```python
from pyrestore import make_pairs, run_task

result = run_task(
    "data/shenzhen_prs11/manifest.csv",
    "tasks/prs11.yaml",
    {"vlm": {"offline": True}},            # replay: no request, no image leaves the machine
    cv_features="data/shenzhen_prs11/cv_features.csv",
    vlm_scores="data/shenzhen_prs11/vlm_scores.csv",
    reference="data/shenzhen_prs11/reference.csv",
    check_files=False,
    out_dir="outputs/manual_prs11",
)
print(result["validation_status"])         # validated

pairs = make_pairs("data/demo_pairs/manifest.csv")   # four synthetic pairs
pairs.to_csv("outputs/demo_pairs.csv", index=False)
```

For a live run see §2.1.

`run_task` parameters:

| Parameter | Required | Meaning |
|---|---|---|
| `source` | yes | manifest CSV/DataFrame (single-scene) or pair table CSV/DataFrame (paired-scene) |
| `task` | yes | task YAML path or loaded dict |
| `config` | no | config YAML path, dict, or `None` for the defaults in `DEFAULT_CONFIG` (`pyrestore/config.py`) |
| `cv_features`, `vlm_scores` | no | precomputed analyzer tables for an offline/reproduced run; omit both to call the live CV/VLM analyzers |
| `labels` | no | table keyed by `capture_id` (single-scene) or `pair_id` (paired); its columns are attached to the indicator table as `human_*` columns. Labels are not used to compute any metric |
| `reference` | no | the validation reference. Single-scene tasks: continuous values keyed by `capture_id`, compared through the task's `validation.mapping`. Paired tasks: categorical labels keyed by `pair_id` in the task's `validation.label_column` |
| `check_files` | no | `True` (default) requires every image file to exist; `False` for replays from precomputed tables without images |
| `make_map` | no | `True` (default) runs LISA screening and writes the HTML map when the task declares `spatial` |
| `out_dir` | no | output directory; defaults to `<config output.dir>/<task_id>`, i.e. `outputs/<task_id>/` |

Validation runs when a `reference` table is passed, or when the task's `validation.reference`
names a CSV that exists. A single-scene task given a reference but no `validation.mapping` stops
with an error; a run without any reference is reported `not_validated`. Continuous
(single-scene) validation compares only records with `vlm_status = ok`, and each target gets its
own status (`validated`, `no_overlap`, `insufficient_sample`, `constant_input`, `missing_column`).
Classification (paired) validation keeps every pair with a reference label: a failed call counts
as a missing prediction (`n_missing_prediction`), an abstention is counted separately
(`n_abstain`), and the overall metrics count both as wrong answers.

Offline/reproduced runs pass `cv_features=` and/or `vlm_scores=` tables carrying the analyzer
contract and provenance columns. Standalone validation and map functions remain importable from
`pyrestore.validate` and `pyrestore.map` for notebook use.

## 6. Outputs (identical for every task)

Every file below is written under one run directory: `out_dir` if you passed it, otherwise
`outputs/<task_id>/` relative to the current working directory (for example
`outputs/restorative_quality_prs11/`). A run first writes to a temporary staging directory next
to that path. A run that fails before publication (invalid input or task contract, analyzer or
validation error) leaves the previously published files in place. Publication then replaces the
managed files one by one, so an interruption during that final step is not covered.

| File | Content |
|---|---|
| `observations.csv` | manifest, or all candidate pairs incl. excluded ones; portable image paths + SHA-256 |
| `cv_features.csv`, `vlm_scores.csv` | per-capture / per-pair analyzer outputs with `*_status` |
| `indicators.gpkg`, `indicators.csv` | analysis-ready dataset (EPSG:4326 points) |
| `quality_report.csv` | counts: inputs, valid coordinates, per-analyzer success/error, labelled rows |
| `validation_report.csv` | target status, reference type, overlap; continuous targets: Pearson r with p and 95% CI, Spearman ρ, and calibration (predicted/reference mean, SD and range, distinct predicted values, MAE, mean bias); classification: selective + overall metrics, missing/invalid/abstention counts. Continuous targets compare only records with `vlm_status = ok`; classification counts failed calls as missing predictions and abstentions separately |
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
| rows with `cv_status='error'` and `cv_error` "No module named 'torch'" | the live CV channel needs the optional extra: `uv sync --extra dev --extra cv --frozen`, or pass a precomputed `cv_features` table; the VLM channel still runs |
| slow VLM runs / proxy drops | images are auto-downscaled (`vlm.max_image_px`); re-running reuses cached successes and only re-sends the failed or uncached records (§2.1) |

## 8. Interpretation limits (read before publishing results)

- VLM outputs are schema-constrained **interpretations**; validate against a task-appropriate
  reference before quoting any accuracy.
- State the reference type and target status: `no_overlap`, `constant_input` and
  `partially_validated` are not equivalent to `validated`.
- LISA clusters are screening candidates for follow-up investigation.
- Renewal detection needs genuine temporal evidence; a single image can never support that claim.
