# PyRestore 用户手册

[English](USER_MANUAL.md)

PyRestore 用两种方式为街景照片评分，把结果合并到一张表里，并绘制地图。本手册依次说明安装、两个现成案例、处理自己的照片、输出文件和第一次运行时常见的错误。

PyRestore 需下载到自己的电脑上使用。本项目不提供可以在线上传照片的服务；3.7 节的上传页面在本机运行，使用你自己的密钥。没有密钥时，仍可运行两个现成案例和全部测试，并计算三项视觉指标；只有新的 PRS-11 评分需要密钥。

## 1. 安装

需要 Python 3.10 或更高版本和 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/GuojialeGeographer/2026GProject.git
cd 2026GProject
uv sync --extra dev --extra app
```

| 安装内容 | 命令 | 增加的软件 | 用途 |
|---|---|---|---|
| 基础 + dev | `uv sync --extra dev` | pandas、GeoPandas、folium、scikit-learn、pytest、Jupyter 内核 | 用已保存的表格运行两个 notebook，93 项测试（跳过页面渲染测试） |
| 基础 + dev + app | `uv sync --extra dev --extra app` | Streamlit | 全部 94 项测试，包括页面渲染 |
| 基础 + dev + app + cv | `uv sync --extra dev --extra cv --extra app` | PyTorch、transformers、OpenCV（约 2 GB） | 对照片运行 SegFormer，包括在上传页面上（3.7 节），以及该页面的模糊检查 |

所有命令都在仓库目录下用 `uv run` 运行，这样使用的是项目自己的环境。

## 2. 运行两个现成案例

```bash
uv run pytest                              # 安装 dev 和 app 后共 94 项测试
uv run python scripts/run_notebooks.py     # 运行两个 notebook，约三分钟
uv run --with jupyterlab jupyter lab notebooks   # 或在 JupyterLab 中打开
```

| Notebook | 数据 | 内容 | 还需要 |
|---|---|---|---|
| `01_shenzhen_validation.ipynb` | 深圳 465 条有人工评分的记录（仅表格） | 视觉指标、VLM 评分与人工评分的比较；五个留出城区块的预测；地图 | 无 |
| `02_milan_demo.ipynb` | 米兰 59 张开放照片 | 从照片清单到合并表和交互地图 | 无；装有 `cv` 依赖时对照片运行 SegFormer；有密钥并设 `RESCORE = True` 时重新评分 |

两个 notebook 的说明文字为英文。报告中的表和图由脚本生成：

```bash
uv run python scripts/shenzhen_tables.py --lang zh              # 图 12、图 14（表 9 至表 12 由不带 --lang 的运行生成，约 15 分钟）
uv run python scripts/make_shenzhen_map.py --lang zh            # 图 13（不带 --lang 的运行还生成交互地图 docs/shenzhen_map.html）
uv run python scripts/milan_05_outputs.py                       # 米兰合并表和交互地图
uv run python scripts/make_milan_figure.py --lang zh            # 图 16（用已保存的截图）
uv run python scripts/make_framework_figure.py --lang zh        # 图 2
uv run python scripts/milan_03_cv.py --lang zh                  # 图 3（需要 cv 依赖）
uv run python scripts/make_diagrams.py --lang zh                # 图 4 至图 9
uv run python scripts/make_screen_figures.py --lang zh          # 图 10、图 11 和图 15（用已保存的截图）
uv run python scripts/make_deck_figures.py --lang zh            # 演示稿用图
```

去掉 `--lang zh` 得到英文图。图 1 用 draw.io 绘制（`report/zh/figures/stress_schematic_zh.drawio`）。报告、演示稿和项目页面由同一批结果表构建，需要 pandoc、poppler 和 LibreOffice：

```bash
uv run --with python-docx python report/build_report.py --lang zh                       # 去掉 --lang zh 得到英文版
uv run --with python-docx --with python-pptx python report/build_slides.py --lang zh
uv run --with python-docx --with python-pptx python report/check_numbers.py --lang zh   # 对照结果表核对数字
uv run --with python-docx python report/build_page.py                                   # docs/index.html 和 docs/index.zh-CN.html
```

## 3. 为自己的照片评分

### 3.1 清单

清单是一个 CSV 文件，每张照片一行。

| 列 | 必需 | 含义 |
|---|---|---|
| `capture_id` | 是 | 照片的唯一名称 |
| `site_id` | 是 | 地点名称，可以与 `capture_id` 相同 |
| `image_path` | 是 | 图像文件的路径，相对于清单文件 |
| `lon`、`lat` | 是 | WGS 84 坐标，单位为度 |
| `captured_at`、`heading`、`camera`、`source`、`licence` | 否 | 原样保留到输出中 |

### 3.2 密钥

评分时，每张照片通过与 OpenAI 接口兼容的服务发给视觉语言模型。

```bash
cp -n .env.example .env      # 然后把密钥填入 .env
```

`.env` 中保存 `OPENAI_API_KEY`；服务不是 OpenAI 时，还要填 `OPENAI_BASE_URL`。git 会忽略这个文件。密钥在发出请求时从环境变量读取。服务返回的错误信息保存在 `vlm_error` 列，分享输出表之前请先查看这一列。

### 3.3 新城市的配置文件

复制 `config/new_city.yaml`，修改其中标出的六行。不要从 `config/milan.yaml` 开始：该文件设为读取已保存的评分（`offline: true`），并带有米兰案例的模型名、服务标签、缓存文件、输出目录和数据说明。

```yaml
vlm:
  model: your-vision-model          # 所用服务中接受图像输入的模型
  provider_id: your-endpoint        # 服务的标签，可任意取名，随评分一起保存
  offline: false                    # false：缓存里没有的照片会发给模型
  allow_remote_images: true         # 只用于允许外发的照片
  cache_db: cache/my_city.sqlite    # 每个项目一个缓存文件
output:
  dir: outputs/my_city              # 每个项目一个输出目录
provenance:
  data_status: 120 photos of ..., taken ..., licence ...
```

- `config/milan.yaml` 中的 `gpt-6-luna` 和 `gisphere-newapi` 是米兰那次运行的模型和服务标签。请在自己的配置中填写服务支持的模型名称，并为服务选用固定的标签。更换标签会改变缓存键。服务不提供所填模型时可能返回 `model_not_found`。
- 设为 `offline: true` 时不发送任何内容，缓存里没有的照片都会得到错误 `offline mode: no cached VLM response`。
- SegFormer 需要 `cv` 依赖（`uv sync --extra dev --extra app --extra cv`）。没有安装时，可用 `cv_features=` 传入已保存的视觉指标表。
- 运行结束后，先看 `quality_report.csv`（成功和出错的数量），再看 `provenance.csv` 中的 `spatial_note`：有效评分的照片少于九张，或所有评分都相同时，程序跳过 Moran's I 和地图。

### 3.4 运行

```python
from pyrestore import run_task

result = run_task("my_city/manifest.csv", "tasks/prs11.yaml", "my_city/config.yaml")
print(result["indicators"].head())
print(result["quality"])        # 成功和失败的照片数量
```

`run_task` 的常用参数：

| 参数 | 用途 |
|---|---|
| `cv_features=`、`vlm_scores=` | 传入已保存的表格，不再运行 SegFormer 或 VLM |
| `reference=` | 带 `capture_id` 的人工评分表，评分将与它比较 |
| `labels=` | 一张表，其各列加上前缀 `human_` 后并入输出 |
| `make_map=False` | 跳过 Moran's I 和地图 |
| `check_files=False` | 不要求图像文件存在（用于从已保存表格运行） |
| `out_dir=` | 输出目录 |

只要照片文件、`capture_id`、任务、模型和请求设置都没有变，缓存文件也还在，第二次运行就读取缓存，不发送任何内容。

要像米兰案例那样生成弹出框里带照片的地图：

```python
from pyrestore.map import photo_map

photo_map(result["indicators"], "vlm_restorative_average", "outputs/my_city/photo_map.html",
          image_dir="my_city", credit="Photo (c) ...", vmin=0.0, vmax=1.0)
```

### 3.5 任务文件

`tasks/prs11.yaml` 规定提示词文件、回复必须包含的字段（四个 0 到 1 之间的评分）、由它们计算的均值、用于比较的人工评分表的列，以及地图设置。换一套提示词只需新建一个 YAML 文件和一份提示词文本，不必改代码。

### 3.6 可选：先验评分

部分照片已有人工评分时，模型比较可以多用一个预测变量，即先验评分：对每张照片，取城市其他区域中与它最相似的 k 张已评分照片的人工评分均值。相似度是图像向量的余弦相似度，图像向量由用户提供（深圳案例使用随数据发布的 CLIP 向量，软件包本身不计算图像向量）。

```python
import numpy as np
from pyrestore.benchmark import PRIOR_COLUMN, compare, cosine_similarity, longitude_blocks

vectors = np.load("my_city/image_vectors.npy")          # 每行对应表中的一行，顺序相同
blocks = longitude_blocks(table["lon"], 5)
scores, settings, predictions = compare(
    table, "human_mean",
    {"VLM": vlm_columns, "VLM + prior": vlm_columns + [PRIOR_COLUMN]},
    blocks, similarity=cosine_similarity(vectors))
```

检索时，一张照片不会检索到自己，也不会检索到同一城区块的照片；k 在训练块内从 2、5、10、20 和 40 中选取。没有人工评分的城市不能使用这一步：其他城市的评分不会被借用，米兰案例也没有使用。

**把同样的评分写进提示词。** 相似照片的人工评分也可以直接提供给 VLM。`run_task` 和 `score_vlm_batch` 接受参数 `similar_places`，默认关闭：它为某个 `capture_id` 给出一组已有人工评分的相似照片，每张带一段简短描述和各维度评分。这些内容写在该照片的提示词里，位于任务提示词之后。

```python
similar = {"photo_017": [
    {"description": "A quiet street with tall trees on both sides.",
     "ratings": {"being_away": 0.62, "coherence": 0.48, "scope": 0.55, "fascination": 0.41}},
    {"description": "A wide road with heavy traffic and no trees.",
     "ratings": {"being_away": 0.12, "coherence": 0.57, "scope": 0.44, "fascination": 0.15}},
]}
result = run_task("my_city/manifest.csv", "tasks/prs11.yaml", "my_city/config.yaml", similar_places=similar)
```

相似照片由用户指定；工具箱不替用户检索，也不计算图像向量（`pyrestore.benchmark.most_similar` 可以在给定城区块之外，从相似度矩阵中取出最相似的行）。请去掉照片本身；做检验时，还要去掉所有待预测评分的照片。没有对应条目的照片照常评分。输出表会多一列 `n_similar_places`；缓存键包含这些条目，所以条目变了就会重新请求。深圳的原图已无法取得，这一做法在深圳是用随数据发布的文字描述代替图像来试验的：见 `scripts/shenzhen_text_prior.py` 和 `docs/results/table8_model_comparison.csv` 中三行以 `Text` 开头的结果。

### 3.7 处理少量照片的上传页面

少量照片可以直接在浏览器里分析，不必准备清单，也不必修改默认配置。页面运行在本机，只能从本机访问（见 `.streamlit/config.toml`）。

```bash
uv sync --extra dev --extra cv --extra app
uv run streamlit run upload_app.py
```

在浏览器中打开命令行显示的地址；端口未被占用时是 `http://127.0.0.1:8501`。

1. 需要 PRS-11 评分时，先在启动页面前把自己的密钥填进 `.env`（3.2 节）。在 `.env` 中将 `PYRESTORE_UPLOAD_MODEL` 设为该服务支持的视觉模型名，留空时沿用 `config/milan.yaml` 中的模型。修改后请重启页面。勾选“I agree that my photos are sent to the scoring service”。
2. 选择最多 50 张照片。页面读取 JPG 和 PNG，不读取手机的 HEIC 文件。50 张是一次上传的默认上限，可在启动页面时调整：在 `.env` 中设置 `PYRESTORE_UPLOAD_MAX_PHOTOS`，或在命令行写成 `PYRESTORE_UPLOAD_MAX_PHOTOS=200 uv run streamlit run upload_app.py`。页面适合处理少量照片；处理整座城市的照片时，请把照片列入清单后批量处理（3.1 至 3.4 节），张数不受限制。
3. 页面建议剔除照片时，会出现“Check before the analysis”一栏。每张被建议剔除的照片带一个已勾选的选项并写明原因；取消勾选即保留这张照片。无法读取的文件一律剔除。下面一行显示将分析几张照片，以及是否发送它们的副本。
4. 点击 Analyse。

页面为每张照片显示一行：绿视率、天空占比、围合度、四项 PRS-11 评分及其均值，并提供下载 CSV 表格的按钮。照片带有拍摄位置（EXIF 中的 GPS）时，页面用地图显示拍摄地点，弹出框里是照片；地图会加载该地点周围的 OpenStreetMap 瓦片。

- **分析前的检查。** 页面沿用米兰案例的选片规则。无法作为图像读取的文件一律剔除。照片的清晰度（宽度缩为 640 像素后的拉普拉斯方差）低于这一批照片中位数的四分之一时，记为模糊；至少有三张可读取的照片时才判断模糊。未安装 OpenCV（`cv` 依赖）时，页面跳过这一步并给出提示。带有拍摄位置的照片按拍摄时间排序，缺少时间时按文件名排序，与已保留照片相距不足 50 米的照片被建议剔除；没有位置的照片不检查距离。页面不删除你电脑上的任何文件，被剔除的照片既不分析也不发送。页面不判断图片是不是街景，请自行选择街道视角的照片。
- **发送的内容。** 勾选同意并设置了密钥后，页面把每张保留照片的一份副本发给 `.env` 中的服务（3.2 节）。副本不带元数据（没有位置、设备和时间），并按 `run_task` 的方式缩小。不要发送能辨认出人脸或车牌的照片。不勾选时，照片不会发给评分服务。
- **费用。** 评分服务向密钥的持有人收费。每张照片单独评分，失败的请求可能重试。
- **没有密钥或没有勾选时，** 页面只显示三项视觉指标。没有安装 `cv` 依赖时，页面会标出缺失的指标；有密钥并勾选同意时，评分仍可进行。
- **临时文件。** 本机副本保存在临时目录中，分析结束后删除。页面不缓存回复，重新评分得到的数值可能略有差别。

## 4. 输出文件

所有文件都写入输出目录。

| 文件 | 内容 |
|---|---|
| `indicators.csv`、`indicators.gpkg` | 每张照片一行：清单的列、视觉指标的列、VLM 的列；GeoPackage 带 EPSG:4326 的点几何，可在 QGIS 中打开 |
| `cv_features.csv` | 各类别的占比（`seg_*`）、`GVI`、`SVF`、`enclosure`、颜色和边缘特征值、`cv_status`、`cv_error` |
| `vlm_scores.csv` | `vlm_being_away`、`vlm_coherence`、`vlm_scope`、`vlm_fascination`、`vlm_restorative_average`、`vlm_model`、`prompt_hash`、`cache_hit`、`vlm_status`、`vlm_error` |
| `observations.csv` | 读入后的清单，带 `image_sha256` |
| `validation_report.csv` | 每项评分的 n、Pearson r 及其 95% Fisher 区间、Spearman rho、均值、标准差、均值差；未提供人工评分表时只有 `kind` 和 `status = not_validated` |
| `spatial_stats.csv`、`screening_map.html` | 全局 Moran's I 和交互地图（要求生成地图且至少九张照片有有效评分时） |
| `quality_report.csv` | 行数、有效坐标数、成功数和出错数 |
| `provenance.csv`、`run_manifest.json` | 任务版本、模型、提示词和请求的哈希、软件包版本、时间、本次运行的文件列表 |

取值范围：`GVI`、`SVF`、`enclosure` 和所有 `vlm_*` 评分都在 0 到 1 之间。`cv_status` 和 `vlm_status` 取 `ok` 或 `error`。

## 5. 第一次运行时的常见错误

| 提示 | 原因 | 处理 |
|---|---|---|
| `Image manifest not found` | 清单路径有误 | 路径相对于运行命令时所在的目录 |
| `Image manifest is missing required columns` | 缺少必需的列，或列名拼写有误 | 补上该列；列名区分大小写 |
| `Manifest references N missing image(s)` | `image_path` 没有指向文件 | 路径相对于清单文件 |
| `Remote image transmission is disabled` | `allow_remote_images` 为 false | 照片允许外发时，在配置中改为 true |
| `offline mode: no cached VLM response` | `offline: true`，而照片不在缓存中 | 设 `offline: false`，或传入 `vlm_scores=` |
| `OPENAI_API_KEY not set` | 没有 `.env`，或其中没有密钥 | 把 `.env.example` 复制为 `.env` 并填写 |
| `vlm_error` 中出现 `model_not_found`（HTTP 404） | 服务不提供配置中所填的模型 | 修改 `vlm.model` |
| `cv_error` 中出现 `No module named 'torch'` | 没有安装 `cv` 依赖 | 运行 `uv sync --extra dev --extra app --extra cv`，或传入 `cv_features=` |
| notebook 找不到仓库 | Jupyter 是在仓库之外启动的 | 在仓库目录内启动 |
| 地图上只有点位，背景空白 | 底图需要联网：打开页面时才从 OpenStreetMap 服务器加载瓦片 | 联网后刷新页面 |

评分失败的照片保留原来的一行，`vlm_status = error`，原因写在 `vlm_error` 中；其余照片继续处理。`quality_report.csv` 统计失败的数量。

## 6. 结果的解读

- VLM 评分是模型的估计。在深圳的 465 张照片上，VLM 四维均值与人工评分四维均值的相关系数为 r = 0.34；需要依据评分作决定时，仍应做问卷调查。
- 米兰的评分没有与人工评分比较。
- 先验评分描述的是同一城市中已评分的照片。它是模型比较中的一个预测变量，不写入 `indicators.csv`。
- GVI 只统计植被类；草地属于地形（terrain）类。SVF 是前视照片中天空像素所占的比例。
- 许可：代码采用 MIT 许可；米兰照片为 CC BY-SA 4.0（© KartaView 贡献者），示例照片为 CC BY-SA 3.0；深圳的街景原图不随仓库分发。详见各数据目录中的 `SOURCE.md`。
