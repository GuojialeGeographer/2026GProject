# PyRestore user manual

[中文](USER_MANUAL.zh-CN.md)

PyRestore scores street-view photos in two ways, joins the results in one table and draws a map.
This manual covers installation, the two prepared cases, running the toolbox on your own photos,
the output files and common errors on a first run.

PyRestore runs on your computer, including the upload page in Section 3.7. The public project page
does not accept photos. You can run both cases, run all tests and compute the three visual indicators
without a key. Only new PRS-11 scores require a key.

## 1. Install

You need Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/GuojialeGeographer/2026GProject.git
cd 2026GProject
uv sync --extra dev --extra app
```

| Install | Command | What it adds | Needed for |
|---|---|---|---|
| base + dev | `uv sync --extra dev` | pandas, GeoPandas, folium, scikit-learn, pytest, Jupyter kernel | both notebooks with stored tables, 93 tests (page rendering skipped) |
| base + dev + app | `uv sync --extra dev --extra app` | Streamlit | all 94 tests, including page rendering |
| base + dev + app + cv | `uv sync --extra dev --extra cv --extra app` | PyTorch, transformers, OpenCV (about 2 GB) | running SegFormer on photos, including on the upload page (section 3.7), and the blur check of that page |

Run every command from the repository folder and with `uv run`, which uses the project
environment.

## 2. Run the two prepared cases

```bash
uv run pytest                              # 94 tests with dev and app
uv run python scripts/run_notebooks.py     # runs both notebooks, about three minutes
uv run --with jupyterlab jupyter lab notebooks   # or open them in JupyterLab
```

| Notebook | Data | What it shows | Needs |
|---|---|---|---|
| `01_shenzhen_validation.ipynb` | 465 Shenzhen records with human ratings (tables only) | visual indicators and VLM scores compared with the human ratings; prediction for five spatial blocks held out in turn; maps | nothing else |
| `02_milan_demo.ipynb` | 59 open photos in Milan | from the photo manifest to the merged table and the interactive map | nothing else; with the `cv` extra SegFormer runs on the photos; with a key and `RESCORE = True` the photos are scored again |

The tables and figures of the report are made by scripts:

```bash
uv run python scripts/shenzhen_tables.py              # Tables 9 to 12, Figures 12 and 14 (about 15 minutes)
uv run python scripts/make_shenzhen_map.py            # Figure 13 and the interactive map docs/shenzhen_map.html
uv run python scripts/milan_05_outputs.py             # Milan table and interactive map
uv run python scripts/make_milan_figure.py            # Figure 16 (from the stored screenshots)
uv run python scripts/make_framework_figure.py        # Figure 2
uv run python scripts/milan_03_cv.py --figure-only    # Figure 3 (needs the cv extra)
uv run python scripts/make_diagrams.py                # Figures 4 to 9
uv run python scripts/make_screen_figures.py          # Figures 10, 11 and 15 (from the stored screenshots)
uv run python scripts/make_deck_figures.py            # pictures of the slides
```

Every figure script takes `--lang zh` for Chinese labels. Figure 1 is drawn in draw.io
(`docs/figures/stress_schematic.drawio`). The report, the slides and the project page are built
from the same result tables; this needs pandoc, poppler and LibreOffice:

```bash
uv run --with python-docx python report/build_report.py                         # add --lang zh for Chinese
uv run --with python-docx --with python-pptx python report/build_slides.py      # add --lang zh for Chinese
uv run --with python-docx --with python-pptx python report/check_numbers.py     # numbers against the result tables
uv run --with python-docx python report/build_page.py                           # docs/index.html and docs/index.zh-CN.html
```

## 3. Score your own photos

### 3.1 The manifest

A CSV file with one row per photo.

| Column | Required | Meaning |
|---|---|---|
| `capture_id` | yes | unique name of the photo |
| `site_id` | yes | name of the place; may equal `capture_id` |
| `image_path` | yes | path of the image file, relative to the manifest |
| `lon`, `lat` | yes | WGS 84 coordinates in degrees |
| `captured_at`, `heading`, `camera`, `source`, `licence` | no | kept in the output as given |

### 3.2 The key

Scoring sends each photo to a vision-language model through an OpenAI-compatible endpoint.

```bash
cp -n .env.example .env      # then put your key in .env
```

`.env` holds `OPENAI_API_KEY` and, for an endpoint other than OpenAI, `OPENAI_BASE_URL`. The file
is ignored by git. The key is read from the environment when a request is made. Error messages of the endpoint are stored in
`vlm_error`; read them before you share an output table.

### 3.3 The config file for a new city

Copy `config/new_city.yaml` and change the six marked lines. Do not start from `config/milan.yaml`:
that file is set to read stored scores (`offline: true`) and carries the model name, the endpoint
label, the cache file, the output folder and the data note of the Milan case.

```yaml
vlm:
  model: your-vision-model          # a model of your endpoint that accepts images
  provider_id: your-endpoint        # any label for the endpoint; stored with the scores
  offline: false                    # false: photos not in the cache are sent to the model
  allow_remote_images: true         # only for photos you are allowed to send
  cache_db: cache/my_city.sqlite    # one cache file per project
output:
  dir: outputs/my_city              # one output folder per project
provenance:
  data_status: 120 photos of ..., taken ..., licence ...
```

- `gpt-6-luna` and `gisphere-newapi` in `config/milan.yaml` are the model and the endpoint label of
  the Milan run. In your own configuration, use a supported model and a stable label for the
  endpoint. Changing this label changes the cache key. An unsupported model may return `model_not_found`.
- With `offline: true` nothing is sent, and every photo that is not in the cache gets the error
  `offline mode: no cached VLM response`.
- SegFormer needs the `cv` extra (`uv sync --extra dev --extra app --extra cv`). Without it, pass a stored visual
  indicator table with `cv_features=`.
- After a run, look at `quality_report.csv` (numbers of successes and errors) and at
  `spatial_note` in `provenance.csv`: Moran's I and the map are skipped when fewer than nine
  photos have a valid score or all scores are equal.

### 3.4 Run

```python
from pyrestore import run_task

result = run_task("my_city/manifest.csv", "tasks/prs11.yaml", "my_city/config.yaml")
print(result["indicators"].head())
print(result["quality"])        # how many photos succeeded and failed
```

Useful arguments of `run_task`:

| Argument | Use |
|---|---|
| `cv_features=`, `vlm_scores=` | give a stored table instead of running SegFormer or the VLM |
| `reference=` | a table of human ratings with `capture_id`; the scores are compared with it |
| `labels=` | a table whose columns are added to the output with the prefix `human_` |
| `make_map=False` | skip Moran's I and the map |
| `check_files=False` | do not require the image files (for runs from stored tables) |
| `out_dir=` | output folder |

A second run reads the cache and sends nothing, as long as the photo files, their `capture_id`, the task,
the model and the request settings are the same and the cache file is still there.

For a map with the photo in the pop-up, as in the Milan case:

```python
from pyrestore.map import photo_map

photo_map(result["indicators"], "vlm_restorative_average", "outputs/my_city/photo_map.html",
          image_dir="my_city", credit="Photo (c) ...", vmin=0.0, vmax=1.0)
```

### 3.5 The task file

`tasks/prs11.yaml` holds the prompt file, the fields the reply must contain (four scores between
0 and 1), the mean that is computed from them, the columns of a reference table they are compared
with, and the map settings. A different prompt is a new YAML file and a new prompt text; no code
changes.

### 3.6 Optional: the prior rating

When some photos already have human ratings, the model comparison can use one more predictor, the
prior rating: for each photo, the mean human rating of the k most similar rated photos in other
parts of the city.
Similarity is the cosine similarity of image vectors that you supply (the Shenzhen case uses the
CLIP vectors published with the data; the package does not compute image vectors).

```python
import numpy as np
from pyrestore.benchmark import PRIOR_COLUMN, compare, cosine_similarity, longitude_blocks

vectors = np.load("my_city/image_vectors.npy")          # one row per row of the table, same order
blocks = longitude_blocks(table["lon"], 5)
scores, settings, predictions = compare(
    table, "human_mean",
    {"VLM": vlm_columns, "VLM + prior": vlm_columns + [PRIOR_COLUMN]},
    blocks, similarity=cosine_similarity(vectors))
```

A photo never finds itself or a photo of its own block, and k is chosen from 2, 5, 10, 20 and 40
inside the training blocks. A city without human ratings cannot use this step: ratings from another
city are not carried over, and the Milan case does not use it.

**The same ratings in the prompt.** The human ratings of similar photos can also be given to the VLM
itself. `run_task` and `score_vlm_batch` take `similar_places`, which is off by default: for a
`capture_id`, a list of similar photos that people have rated, each with a short description and
its ratings. They are written into the prompt of that photo, after the task prompt.

```python
similar = {"photo_017": [
    {"description": "A quiet street with tall trees on both sides.",
     "ratings": {"being_away": 0.62, "coherence": 0.48, "scope": 0.55, "fascination": 0.41}},
    {"description": "A wide road with heavy traffic and no trees.",
     "ratings": {"being_away": 0.12, "coherence": 0.57, "scope": 0.44, "fascination": 0.15}},
]}
result = run_task("my_city/manifest.csv", "tasks/prs11.yaml", "my_city/config.yaml", similar_places=similar)
```

You choose the similar photos; the toolbox does not search for them and computes no image vectors
(`pyrestore.benchmark.most_similar` picks the most similar rows of a similarity matrix outside
given blocks). Leave out the photo itself, and in a test every photo whose rating the test is meant
to predict. A photo without an entry is scored as usual. The output table gets a column
`n_similar_places`, and the cache key covers the entries, so other entries mean a new request.
In Shenzhen this was tried with the published text descriptions in place of the images, which are
no longer available: see `scripts/shenzhen_text_prior.py` and the three `Text ...` rows of
`docs/results/table8_model_comparison.csv`.

### 3.7 The upload page for a few photos

You can analyse a few photos in your browser without preparing a manifest or editing the default
configuration. The page runs on your computer and is accessible only from it (see `.streamlit/config.toml`).

```bash
uv sync --extra dev --extra cv --extra app
uv run streamlit run upload_app.py
```

Open the address that the command prints, `http://127.0.0.1:8501` unless that port is taken.

1. For PRS-11 scores, put your own key in `.env` (section 3.2) before you start the page.
   Set `PYRESTORE_UPLOAD_MODEL` in `.env` to a vision model supported by your endpoint, or leave
   it blank to use the model in `config/milan.yaml`. Restart after changing these settings. Tick
   "I agree that my photos are sent to the scoring service".
2. Choose up to 50 photos. JPG and PNG are read; HEIC files of a phone are not. The limit of 50
   applies to one upload and can be changed when the page is started: set
   `PYRESTORE_UPLOAD_MAX_PHOTOS` in `.env`, or on the command line as in
   `PYRESTORE_UPLOAD_MAX_PHOTOS=200 uv run streamlit run upload_app.py`. The page is meant for a
   small set of photos. For a whole city, list the photos in a manifest and process them in a
   batch (sections 3.1 to 3.4), which has no limit on the number of photos.
3. Read "Check before the analysis", which appears when the page proposes to leave photos out.
   Untick a flagged photo to keep it. Unreadable files are always excluded. The line
   below states how many photos will be analysed and whether copies of them will be sent.
4. Press Analyse.

The page shows one row per photo with green view, sky share, enclosure, the four PRS-11 scores and
their mean, and a button that downloads the table as a CSV file. If a photo carries its position
(GPS in the EXIF data), a map shows where the photos were taken, with the photo in the pop-up; the
map loads OpenStreetMap tiles around that place.

- **The check before the analysis.** The page applies the rules with which the photos of the Milan
  case were chosen. A file that cannot be read as an image is always left out. A photo counts as
  blurred when its sharpness (variance of the Laplacian at a width of 640 pixels) is below a quarter
  of the median for the readable photos. The check runs only with at least three readable photos.
  If OpenCV (the `cv` extra) is missing, the page skips this check and displays a notice. Photos with a position are taken in the
  order of their capture time, or of their file names when a time is missing, and a photo less than
  50 m from one already kept is proposed for leaving out; photos without a position are not checked
  for distance. Nothing is deleted from your computer, and a photo that is left out is neither
  analysed nor sent. The page does not judge whether a picture shows a street: choose street-level
  photos yourself.
- **What is sent.** If you tick the box and have set a key, the page sends a copy of each retained photo
  to the endpoint in `.env` (section 3.2). The copy has no
  metadata (no position, device or time) and is downsized as in `run_task`. Do not send photos in
  which people or number plates can be recognised. Without the tick no photos are sent to the scoring service.
- **Who pays.** The service charges the key owner. Each photo is scored separately and a failed request may be retried.
- **Without a key, or without the tick,** the page shows the three visual indicators only. If
  `cv` is missing, the page flags the missing indicators. Scoring still works with a key and consent.
- **Temporary files.** The local copies are held in a temporary folder that is deleted after the
  analysis. The page does not cache replies. If you request scores again, the values may differ slightly.

## 4. Output files

All files go to the output folder.

| File | Content |
|---|---|
| `indicators.csv`, `indicators.gpkg` | one row per photo: manifest columns, visual indicator columns, VLM columns; the GeoPackage has point geometry in EPSG:4326 and opens in QGIS |
| `cv_features.csv` | class shares (`seg_*`), `GVI`, `SVF`, `enclosure`, colour and edge values, `cv_status`, `cv_error` |
| `vlm_scores.csv` | `vlm_being_away`, `vlm_coherence`, `vlm_scope`, `vlm_fascination`, `vlm_restorative_average`, `vlm_model`, `prompt_hash`, `cache_hit`, `vlm_status`, `vlm_error` |
| `observations.csv` | the manifest as read, with `image_sha256` |
| `validation_report.csv` | per score: n, Pearson r with its 95% Fisher interval, Spearman rho, means, standard deviations, mean difference; only `kind` and `status = not_validated` when no reference was given |
| `spatial_stats.csv`, `screening_map.html` | global Moran's I and the interactive map (when the map is requested and at least nine photos have a valid score) |
| `quality_report.csv` | numbers of rows, valid coordinates, successes and errors |
| `provenance.csv`, `run_manifest.json` | task version, model, hashes of prompt and request, package version, time, list of files of the run |

Value ranges: `GVI`, `SVF`, `enclosure` and all `vlm_*` scores are between 0 and 1. `cv_status`
and `vlm_status` are `ok` or `error`.

## 5. Errors on a first run

| Message | Cause | What to do |
|---|---|---|
| `Image manifest not found` | wrong path to the manifest | give the path relative to the folder you run from |
| `Image manifest is missing required columns` | a required column is absent or misspelled | add the column; names are case-sensitive |
| `Manifest references N missing image(s)` | `image_path` does not point to a file | paths are relative to the manifest file |
| `Remote image transmission is disabled` | `allow_remote_images` is false | set it to true in the config if the photos may be sent |
| `offline mode: no cached VLM response` | `offline: true` and the photo is not in the cache | set `offline: false`, or give `vlm_scores=` |
| `OPENAI_API_KEY not set` | no `.env` or no key in it | copy `.env.example` to `.env` and fill it in |
| `model_not_found` (HTTP 404) in `vlm_error` | the endpoint does not serve the model named in the config | change `vlm.model` |
| `No module named 'torch'` in `cv_error` | the `cv` extra is not installed | `uv sync --extra dev --extra app --extra cv`, or give `cv_features=` |
| a notebook cannot find the repository | Jupyter was started outside the repository | start it inside the repository folder |
| a map shows the points on a blank background | the base map needs an internet connection: its tiles are loaded from OpenStreetMap servers when the page opens | connect to the internet and reload the page |

A photo that fails keeps its row with `vlm_status = error` and the message in `vlm_error`; the
rest of the run continues. `quality_report.csv` counts the failures.

## 6. Reading the results

- The VLM scores are model estimates. On the 465 Shenzhen photos their mean correlates with the
  mean human rating at r = 0.34, so a survey is still needed where decisions depend on the ratings.
- The Milan scores have not been compared with human ratings.
- The prior rating describes rated photos of the same city. It is a predictor in the model
  comparison and is not written to `indicators.csv`.
- GVI counts the vegetation class; grass is in the class terrain. SVF is the share of sky pixels
  in a forward-looking photo.
- Licences: the code is MIT; the Milan photos are CC BY-SA 4.0 (© KartaView contributors), the
  example photo is CC BY-SA 3.0; the Shenzhen images are not distributed. See the `SOURCE.md`
  file in each data folder.
