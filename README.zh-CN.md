# PyRestore

[English](README.md)

**基于街景图像的城市恢复性品质评估 Python 工具箱。**

PyRestore 读取带坐标的街景照片，为每张照片记录以下数据。

1. 由语义分割（SegFormer-B0）得到三项视觉指标：绿视率（`GVI`）、天空占比（`SVF`）和围合度（建筑、墙和围栏）；
2. 由视觉语言模型（VLM）按简版感知恢复性量表（PRS-11）给出四个 0 到 1 之间的评分：远离日常、连贯性、延展性和吸引力，以及四维均值。

工具箱导出 CSV 文件、GeoPackage 和交互地图。同一批照片有人工评分时，还可将模型评分与人工评分比较。

![PyRestore 技术路线](report/zh/figures/fig_framework_zh.png)

*示例照片：“Città Studi”，作者 Jwslubbock，维基共享资源，CC BY-SA 3.0。步骤 06 的照片 © KartaView 贡献者，CC BY-SA 4.0，经裁剪。底图 © OpenStreetMap 贡献者。人工评分：Ma 和 Kwan（2026）。区界：DataV.GeoAtlas。本图按 CC BY-SA 4.0 共享。*

本项目是 Politecnico di Milano 2025/26 学年 054183 GeoInformatics Project 的课程项目。作者：Jiale Guo。指导教师：Prof. Daniele Oxoli、Prof. Lorenzo Gianquintieri。

- 报告：[中文](docs/PyRestore_Report_zh.pdf)、[English](docs/PyRestore_Report.pdf)
- 演示稿：[中文 PDF](docs/PyRestore_Slides_zh.pdf)、[中文 PowerPoint](docs/PyRestore_zh.pptx)、[English PDF](docs/PyRestore_Slides.pdf)、[English PowerPoint](docs/PyRestore.pptx)
- [用户手册](USER_MANUAL.zh-CN.md)和[项目页面](https://guojialegeographer.github.io/2026GProject/index.zh-CN.html)，页面上有两个 notebook 的网页版
- 交互地图：[米兰](https://guojialegeographer.github.io/2026GProject/milan_map.html)，59 张照片，弹出框里可以看到照片；[深圳](https://guojialegeographer.github.io/2026GProject/shenzhen_map.html)，465 个点位，弹出框列出 VLM 四维均值和人工评分

## 安装并运行两个案例

需要 Python 3.10 或更高版本和 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/GuojialeGeographer/2026GProject.git
cd 2026GProject
uv sync --extra dev --extra app        # 包含上传页面的测试
uv run pytest                          # 94 项测试
uv run python scripts/run_notebooks.py # 两个 notebook，约三分钟
```

不需要密钥，也不需要独立显卡：两个 notebook 读取仓库里已保存的表格。

| Notebook | 案例 | 内容 |
|---|---|---|
| [`01_shenzhen_validation.ipynb`](notebooks/01_shenzhen_validation.ipynb) | 深圳 465 张有人工评分的照片（仅表格） | 视觉指标、VLM 评分与人工评分的比较；留出城区的预测 |
| [`02_milan_demo.ipynb`](notebooks/02_milan_demo.ipynb) | 米兰 59 张开放照片 | 从照片清单到合并表和交互地图 |

两个 notebook 的说明文字为英文。

## 在自己的电脑上使用

PyRestore 需下载到自己的电脑上运行。本项目不提供可以在线上传照片的服务：项目页面只展示报告、地图和 notebook。

**上传页面。**少量照片可以在本机网页上分析，无需清单：

1. 按上文下载并安装，同时安装分割模型所需的依赖（连同 PyTorch 约 2 GB）。首次使用时会下载模型权重。

   ```bash
   uv sync --extra dev --extra app --extra cv
   ```

2. 需要 PRS-11 评分时，把自己的密钥填进 `.env`。密钥须来自接受图像输入、与 OpenAI 接口兼容的服务，请求费用记在这个密钥上。

   ```bash
   cp -n .env.example .env                   # 保留已有的 .env
   ```

   在 `.env` 中填写 `OPENAI_API_KEY`，核对 `OPENAI_BASE_URL`。将 `PYRESTORE_UPLOAD_MODEL` 设为该服务支持的视觉模型名，留空时沿用 `config/milan.yaml` 中的模型。修改后请重启页面。

3. 启动页面，打开它给出的地址：

   ```bash
   uv run streamlit run upload_app.py     # http://127.0.0.1:8501
   ```

页面一次接受最多 50 张 JPG 或 PNG 照片；启动时可用 `PYRESTORE_UPLOAD_MAX_PHOTOS` 调整上限，整座城市的照片按清单批量处理，张数不受限制（见用户手册）。无法读取的文件一律剔除。模糊或与已保留照片相距不足 50 米的照片默认剔除，取消勾选即可保留。随后页面在本机计算三项视觉指标。只有设置了密钥并勾选同意，页面才把去除元数据的副本发给评分服务，发送前显示将发送的张数。

计算三项视觉指标、运行两个 notebook 和全部测试都不需要密钥。只有新的 PRS-11 评分需要密钥。

**在 Python 中处理自己的照片。**请先自行选片并准备清单。以下调用会跳过上传页面的选片检查。

```python
from pyrestore import run_task

result = run_task(
    "my_city/manifest.csv",        # capture_id, site_id, image_path, lon, lat
    "tasks/prs11.yaml",            # 提示词和输出字段
    "my_city/config.yaml",         # 由 config/new_city.yaml 复制而来
)
result["indicators"]               # 每张照片一行
```

清单、设置、输出文件和常见错误见[用户手册](USER_MANUAL.zh-CN.md)。

## 结果要点

深圳，465 张有 PRS-11 人工评分的街景照片（Ma 和 Kwan，2026）：

| | 结果 |
|---|---|
| 视觉指标与人工评分四维均值 | *r* = 0.28（绿视率）、−0.21（天空占比）、−0.11（围合度） |
| VLM 评分与人工评分 | 四维均值 *r* = 0.34（95% 区间 0.26 至 0.40）；远离日常 0.57，延展性 0.37，吸引力 0.16，连贯性 0.11 |
| 留出城区的预测，岭回归，*R*² | 视觉指标 0.065，VLM 评分 0.150，两者合用 0.158 |
| VLM 评分与视觉指标相比 | *R*² 高 0.085（95% 区间 0.037 至 0.133） |
| 加入先验评分（训练区内相似照片的人工评分均值） | 仅用先验评分 0.246，与 VLM 评分合用 0.314 |
| 每个训练块只保留 20 张已评分照片（30 次抽取的中位数） | 仅用 VLM 评分 0.114，加入先验评分后 0.238 |

米兰：59 张照片都得到了有效的视觉指标和 VLM 评分。公园边缘 13 张照片的四维均值平均为 0.51，街道 46 张为 0.40。米兰照片没有人工评分，该案例只作演示。

## 文件目录

```
pyrestore/      manifest, cv, vlm, cache, harmonise, validate, map, pipeline, config,
                benchmark, plotstyle
tasks/          prs11.yaml 和提示词文本
config/         shenzhen.yaml, milan.yaml, new_city.yaml
data/shenzhen/  清单、视觉指标表、VLM 评分、人工评分、图像向量、文字描述及其评分（仅表格）
data/milan/     59 张照片、清单、署名表、视觉指标表、VLM 评分
data/example/   上图的示例照片及其表格
notebooks/      01_shenzhen_validation.ipynb, 02_milan_demo.ipynb
scripts/        数据处理、分析、绘图和运行 notebook 的脚本
tests/          94 项测试
report/         报告的中英文正文，报告、演示稿和项目页面的构建脚本
docs/           报告、演示稿、图、结果表、两张交互地图、项目页面
upload_app.py   本机上传页面（Streamlit）
```

代码、注释、测试和 notebook 只有英文一份。

## 数据与许可

| 部分 | 来源 | 许可 |
|---|---|---|
| 代码 | 本项目 | MIT（[LICENSE](LICENSE)） |
| `data/shenzhen/` 中的表格 | Ma 和 Kwan（2026）的数据包 | 导出的表格，供复现结果使用；百度街景原图不在仓库中，也不得再分发（[说明](data/shenzhen/SOURCE.md)） |
| `data/milan/images/` | KartaView，序列 7461，2016 年 6 月 15 日 | CC BY-SA 4.0，© KartaView 贡献者（[说明](data/milan/SOURCE.md)） |
| `data/example/` 中的照片 | 维基共享资源，“Città Studi”，作者 Jwslubbock | CC BY-SA 3.0（[说明](data/example/SOURCE.md)） |
| 底图和公园轮廓 | OpenStreetMap | ODbL，© OpenStreetMap 贡献者 |
| `assets/boundaries/` | DataV.GeoAtlas 区界 | 仅作地图底图（[说明](assets/boundaries/README.md)） |

MIT 许可只适用于代码，照片保留各自的许可。

## 引用

Guo, J. (2026). *PyRestore: Python toolbox for urban restorative quality assessment from street-view
imagery* (version 0.3.0). Project report, 054183 GeoInformatics Project, Politecnico di Milano.
https://github.com/GuojialeGeographer/2026GProject

深圳案例的人工评分来自：

Ma, H. and Kwan, M.-P. (2026). Measuring the psychological restorative quality of urban spaces: a
vision language model-based method. *Scientific Reports* 16, 16534.
https://doi.org/10.1038/s41598-026-43360-8
