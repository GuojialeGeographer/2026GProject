# PyRestore

[中文](README.zh-CN.md)

**Python toolbox for urban restorative quality assessment from street-view imagery.**

PyRestore reads georeferenced street-view photos and records the following values for each photo.

1. Three visual indicators from semantic segmentation (SegFormer-B0): green view index (`GVI`),
   sky share (`SVF`) and enclosure (building, wall and fence).
2. Four scores between 0 and 1 from a vision-language model (VLM), following the short Perceived
   Restorativeness Scale (PRS-11): being away, coherence, scope and fascination, and their mean.

The toolbox exports a CSV file, a GeoPackage and an interactive map. Where human ratings are
available for the same photos, it compares them with the model scores.

![Workflow of PyRestore](docs/figures/fig_framework.png)

*Example photo: "Città Studi" by Jwslubbock, Wikimedia Commons, CC BY-SA 3.0. Photo in step 06
© KartaView contributors, CC BY-SA 4.0, cropped. Base map © OpenStreetMap contributors. Human ratings:
Ma and Kwan (2026). District boundaries: DataV.GeoAtlas. The figure is shared under CC BY-SA 4.0.*

Course project for 054183 GeoInformatics Project, Politecnico di Milano, academic year 2025/26.
Author: Jiale Guo. Supervisors: Prof. Daniele Oxoli and Prof. Lorenzo Gianquintieri.

- Report: [English](docs/PyRestore_Report.pdf), [中文](docs/PyRestore_Report_zh.pdf)
- Slides: [English PDF](docs/PyRestore_Slides.pdf), [English PowerPoint](docs/PyRestore.pptx),
  [中文 PDF](docs/PyRestore_Slides_zh.pdf), [中文 PowerPoint](docs/PyRestore_zh.pptx)
- [User manual](USER_MANUAL.md) and [project page](https://guojialegeographer.github.io/2026GProject/)
  with the notebooks as web pages
- Interactive maps: [Milan](https://guojialegeographer.github.io/2026GProject/milan_map.html), 59 photos with the photo in the pop-up;
  [Shenzhen](https://guojialegeographer.github.io/2026GProject/shenzhen_map.html), 465 positions with the VLM score and the human rating

## Install and run the two cases

Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/GuojialeGeographer/2026GProject.git
cd 2026GProject
uv sync --extra dev --extra app        # includes the upload page rendering test
uv run pytest                          # 94 tests
uv run python scripts/run_notebooks.py # both notebooks, about three minutes
```

No key and no graphics card are needed: both notebooks read the stored tables.

| Notebook | Case | Content |
|---|---|---|
| [`01_shenzhen_validation.ipynb`](notebooks/01_shenzhen_validation.ipynb) | 465 Shenzhen photos with human ratings (tables only) | visual indicators and VLM scores compared with the human ratings; prediction for held-out blocks |
| [`02_milan_demo.ipynb`](notebooks/02_milan_demo.ipynb) | 59 open photos in Milan | from the photo manifest to the merged table and the interactive map |

## Use it on your own computer

Run PyRestore locally. The project page displays the report, maps and notebooks and does not accept uploads.

**Upload page.** A few photos can be analysed on a local web page, without a manifest:

1. Download and install, as above, with the segmentation dependencies (about 2 GB including PyTorch). The model weights download on first use.

   ```bash
   uv sync --extra dev --extra app --extra cv
   ```

2. For PRS-11 scores, put your own key in `.env`. It must be the key of an OpenAI-compatible service
   that accepts images; the requests are charged to this key.

   ```bash
   cp -n .env.example .env                   # keep any existing .env
   ```

   Set `OPENAI_API_KEY` and check `OPENAI_BASE_URL` in `.env`. Set `PYRESTORE_UPLOAD_MODEL` to a
   vision model your endpoint supports. Leaving it blank selects the model in `config/milan.yaml`.
   Restart the page after changing these settings.

3. Start the page and open the address it prints:

   ```bash
   uv run streamlit run upload_app.py     # http://127.0.0.1:8501
   ```

Select up to 50 JPG or PNG photos; `PYRESTORE_UPLOAD_MAX_PHOTOS` changes this limit when the page
is started, and a whole city is processed from a manifest without a limit (see the user manual).
The page excludes unreadable files. It also flags blurred
photos and those taken less than 50 m from a retained photo. Untick a flagged photo to keep it.
The page shows how many photos will be analysed and whether they will be sent for scoring.
It computes the three visual indicators locally. Only with a key and your consent does it send
copies of the retained photos, stripped of metadata, to the scoring service.

Only new PRS-11 scores require a key. Both notebooks and all tests run without one.

**Your own photos in Python.** Select the photos yourself and list them in a manifest. This call skips the upload page’s screening step.

```python
from pyrestore import run_task

result = run_task(
    "my_city/manifest.csv",        # capture_id, site_id, image_path, lon, lat
    "tasks/prs11.yaml",            # prompt and output fields
    "my_city/config.yaml",         # a copy of config/new_city.yaml
)
result["indicators"]               # one row per photo
```

The [user manual](USER_MANUAL.md) explains the manifest, the settings, the output files and common
errors.

## Main results

Shenzhen, 465 street-view photos with PRS-11 human ratings (Ma and Kwan, 2026):

| | Result |
|---|---|
| Visual indicators and the mean of the four dimensions of the human ratings | *r* = 0.28 (green view index), −0.21 (sky share), −0.11 (enclosure) |
| VLM scores and human ratings | *r* = 0.34 for the mean of the four dimensions (95% interval 0.26 to 0.40); being away 0.57, scope 0.37, fascination 0.16, coherence 0.11 |
| Prediction for held-out blocks, ridge regression, *R*² | visual indicators 0.065, VLM scores 0.150, both 0.158 |
| VLM scores compared with visual indicators | *R*² higher by 0.085 (95% interval 0.037 to 0.133) |
| With the prior rating, the mean human rating of similar photos in the training blocks | prior rating alone 0.246, with the VLM scores 0.314 |
| 20 rated photos kept in each training block (median of 30 draws) | 0.114 with the VLM scores, 0.238 after adding the prior rating |

Milan: valid visual indicators and VLM scores for all 59 photos. The mean of the four VLM scores
averages 0.51 for the 13 photos at the park edge and 0.40 for the 46 street photos. The Milan photos
have no human ratings, so this case is a demonstration.

## Repository layout

```
pyrestore/      manifest, cv, vlm, cache, harmonise, validate, map, pipeline, config,
                benchmark, plotstyle
tasks/          prs11.yaml and the prompt text
config/         shenzhen.yaml, milan.yaml, new_city.yaml
data/shenzhen/  manifest, visual indicator table, VLM scores, human ratings, image vectors,
                descriptions and their scores (tables only)
data/milan/     59 photos, manifest, attribution, visual indicator table, VLM scores
data/example/   the example photo of the figure above with its tables
notebooks/      01_shenzhen_validation.ipynb, 02_milan_demo.ipynb
scripts/        data processing, analysis, figures and notebook execution
tests/          94 tests
report/         text of the report in English and Chinese, build scripts for report, slides and project page
docs/           report, slides, figures, result tables, interactive maps, project page
upload_app.py   local upload page (Streamlit)
```

## Data and licences

| Part | Source | Licence |
|---|---|---|
| Code | this project | MIT ([LICENSE](LICENSE)) |
| `data/shenzhen/` tables | data package of Ma and Kwan (2026) | derived tables, shared for reproducing the results; the Baidu street-view images are not included and may not be redistributed ([details](data/shenzhen/SOURCE.md)) |
| `data/milan/images/` | KartaView, sequence 7461, 15 June 2016 | CC BY-SA 4.0, © KartaView contributors ([details](data/milan/SOURCE.md)) |
| `data/example/` photo | Wikimedia Commons, "Città Studi" by Jwslubbock | CC BY-SA 3.0 ([details](data/example/SOURCE.md)) |
| Base maps and park outline | OpenStreetMap | ODbL, © OpenStreetMap contributors |
| `assets/boundaries/` | DataV.GeoAtlas district outlines | map backdrop only ([details](assets/boundaries/README.md)) |

The MIT licence covers the code. The photos keep their own licences.

## Citation

Guo, J. (2026). *PyRestore: Python toolbox for urban restorative quality assessment from street-view
imagery* (version 0.3.0). Project report, 054183 GeoInformatics Project, Politecnico di Milano.
https://github.com/GuojialeGeographer/2026GProject

The human ratings of the Shenzhen case come from:

Ma, H. and Kwan, M.-P. (2026). Measuring the psychological restorative quality of urban spaces: a
vision language model-based method. *Scientific Reports* 16, 16534.
https://doi.org/10.1038/s41598-026-43360-8
