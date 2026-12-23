"""Build the project page in English (docs/index.html) and in Chinese (docs/index.zh-CN.html).

    uv run --with python-docx python report/build_page.py

GitHub Pages publishes the docs/ folder. The two pages have the same short content and link to each
other: what the toolbox does, the workflow figure, the documents with the two interactive maps, and the main results. The values are
read from docs/results/ through the same function as the report (report/build_report.py). The page
stops if a file it links to is missing. Only docs/ is published, so a copy of the Chinese workflow figure
at screen size is written from report/zh/figures/ to docs/figures/zh/.
"""
from __future__ import annotations

import build_report as report
from PIL import Image

DOCS = report.ROOT / "docs"
REPO = "https://github.com/GuojialeGeographer/2026GProject"
STYLE = """
body{font-family:Arial,Helvetica,"PingFang SC","Microsoft YaHei",sans-serif;color:#1a1a1a;max-width:900px;margin:32px auto;padding:0 18px;line-height:1.55}
h1{font-size:26px;margin-bottom:4px} h2{font-size:19px;margin-top:30px;border-bottom:2px solid #0072B2;padding-bottom:4px}
a{color:#0072B2} img{max-width:100%;border:1px solid #d9d9d9} figure{margin:18px 0}
figcaption,small{color:#5f5f5f;font-size:13px} p.switch{float:right;margin:8px 0 0}
"""
PAGES = {
    "en": {
        "file": "index.html", "other": ("index.zh-CN.html", "中文"), "figure": "figures/fig_framework.png",
        "report": "PyRestore_Report.pdf", "slides": "PyRestore_Slides.pdf", "deck": "PyRestore.pptx", "manual": "USER_MANUAL.md",
        "subtitle": "Python toolbox for urban restorative quality assessment from street-view imagery",
        "byline": "Jiale Guo, 054183 GeoInformatics Project, Politecnico di Milano, academic year 2025/26. "
                  "Supervisors: Prof. Daniele Oxoli and Prof. Lorenzo Gianquintieri.",
        "what": "PyRestore reads georeferenced street-view photos, computes the green view index, sky share and enclosure by "
                "semantic segmentation, and asks a vision-language model (VLM) to score the four dimensions of the short Perceived "
                "Restorativeness Scale (PRS-11). The indicators, the scores and the position of each photo are stored in one row. "
                "The toolbox draws interactive maps and, where human ratings exist, compares the scores with them.",
        "use": "Run PyRestore on your own computer. Only new VLM scores require a key. This page displays the "
               "report, maps and notebooks. It does not accept uploads. <a href='{readme}#install-and-run-the-two-cases'>"
               "Installation and use</a> are described in the README.",
        "readme": "README.md",
        "caption": "Workflow of PyRestore. Example photo: Città Studi by Jwslubbock, Wikimedia Commons, CC BY-SA 3.0. Photo in step 06 "
                   "© KartaView contributors, CC BY-SA 4.0, cropped. Base map © OpenStreetMap contributors. Human ratings: Ma and Kwan "
                   "(2026). District boundaries: DataV.GeoAtlas. The figure is shared under CC BY-SA 4.0.",
        "documents": "Documents", "results": "Main results", "licences": "Data and licences",
        "items": ["Report (PDF)", "Slides (PDF, 10 slides)", "Slides (PowerPoint, with speaker notes)",
                  "Notebook 01: Shenzhen, scores compared with human ratings", "Notebook 02: Milan, from open photos to a map",
                  "Interactive map of the {mi.n} Milan photos, with the photo in the pop-up",
                  "Interactive map of the {sz.matched} Shenzhen positions, with the VLM score and the human rating in the pop-up "
                  "(the street-view photos may not be redistributed and are not shown)",
                  "Source code, data and tests on GitHub", "User manual"],
        "points": [
            "Across the {sz.matched} Shenzhen photos, the green view index, sky share and enclosure are weakly correlated with the mean "
            "of the four dimensions of the human ratings (<i>r</i> = {t6.GVI.r}, {t6.SVF.r} and {t6.enclosure.r}).",
            "The mean of the four VLM scores correlates with it at <i>r</i> = {t7.mean.r}. By dimension, the correlation is highest for "
            "being away ({t7.away.r}) and lowest for coherence ({t7.coherence.r}).",
            "When spatial blocks are held out in turn, ridge regression gives <i>R</i>² = {t8.cv.ridge.r2} with the three visual "
            "indicators and {t8.vlm.ridge.r2} with the four VLM scores (difference {d.vlm-cv.ridge}, 95% interval {d.vlm-cv.ridge.lo} "
            "to {d.vlm-cv.ridge.hi}). Adding the human ratings of similar photos in the training blocks raises it to "
            "{t8.vlmprior.ridge.r2}.",
            "The Milan case takes {mi.n} open street-view photos from the manifest to an interactive map. These photos have no "
            "human ratings, so the case is a demonstration.",
        ],
        "licence_text": "The code is under the MIT licence. The Milan photos are © KartaView contributors, CC BY-SA 4.0. The Shenzhen "
                        "street-view images are not distributed; the repository holds the derived tables. Sources and terms are "
                        "listed in the README of the repository.",
    },
    "zh": {
        "file": "index.zh-CN.html", "other": ("index.html", "English"), "figure": "figures/zh/fig_framework_zh.png",
        "report": "PyRestore_Report_zh.pdf", "slides": "PyRestore_Slides_zh.pdf", "deck": "PyRestore_zh.pptx",
        "manual": "USER_MANUAL.zh-CN.md",
        "subtitle": "基于街景图像的城市恢复性品质评估 Python 工具箱",
        "byline": "Jiale Guo，054183 GeoInformatics Project，Politecnico di Milano，2025/26 学年。"
                  "指导教师：Prof. Daniele Oxoli、Prof. Lorenzo Gianquintieri。",
        "what": "PyRestore 读取带坐标的街景照片，用语义分割计算绿视率、天空占比和围合度，并请视觉语言模型（VLM）"
                "按简版感知恢复性量表（PRS-11）的四个维度评分。每张照片的视觉指标、评分和位置保存在同一行。"
                "工具箱可生成交互地图；有人工评分时，可将评分与人工评分比较。",
        "use": "请将 PyRestore 下载到本机运行。只有获取新的 VLM 评分才需要自己的密钥。本页面只展示报告、地图和 notebook，不接收照片。"
               "<a href='{readme}'>安装和使用方法</a>见仓库的 README。",
        "readme": "README.zh-CN.md",
        "caption": "PyRestore 技术路线。示例照片：Città Studi，作者 Jwslubbock，维基共享资源，CC BY-SA 3.0。步骤 06 的照片 "
                   "© KartaView 贡献者，CC BY-SA 4.0，经裁剪。底图 © OpenStreetMap 贡献者。人工评分：Ma 和 Kwan（2026）。"
                   "区界：DataV.GeoAtlas。本图按 CC BY-SA 4.0 共享。",
        "documents": "文档", "results": "主要结果", "licences": "数据与许可",
        "items": ["报告（PDF）", "演示稿（PDF，10 页）", "演示稿（PowerPoint，含讲稿备注）",
                  "Notebook 01：深圳，评分与人工评分的比较（英文）", "Notebook 02：米兰，从开放照片到地图（英文）",
                  "米兰 {mi.n} 张照片的交互地图，弹出框里可以看到照片",
                  "深圳 {sz.matched} 个点位的交互地图，弹出框列出 VLM 四维均值和人工评分（街景照片不能再分发，所以不显示）",
                  "GitHub 上的源代码、数据和测试", "用户手册"],
        "points": [
            "在深圳的 {sz.matched} 张照片中，绿视率、天空占比和围合度与人工评分四维均值的相关都较弱"
            "（<i>r</i> = {t6.GVI.r}、{t6.SVF.r} 和 {t6.enclosure.r}）。",
            "VLM 四维均值与人工评分四维均值的相关系数为 <i>r</i> = {t7.mean.r}。分维度看，远离日常最高（{t7.away.r}），"
            "连贯性最低（{t7.coherence.r}）。",
            "轮流留出整片城区时，岭回归仅用三项视觉指标的 <i>R</i>² 为 {t8.cv.ridge.r2}，用四项 VLM 评分为 {t8.vlm.ridge.r2}"
            "（差值 {d.vlm-cv.ridge}，95% 区间 {d.vlm-cv.ridge.lo} 至 {d.vlm-cv.ridge.hi}）。"
            "加入训练区内相似照片的人工评分后升至 {t8.vlmprior.ridge.r2}。",
            "米兰案例用 {mi.n} 张开放街景照片演示从清单到交互地图的过程。这些照片没有人工评分，案例只作演示。",
        ],
        "licence_text": "代码采用 MIT 许可。米兰照片 © KartaView 贡献者，CC BY-SA 4.0。深圳街景原图不随仓库分发，"
                        "仓库只保存由其导出的表格。各项来源和条款见仓库的 README。",
    },
}


def fill(text: str, numbers: dict[str, str]) -> str:
    for key, value in numbers.items():
        text = text.replace("{" + key + "}", value)
    if "{" in text:
        raise SystemExit(f"a value is missing in: {text}")
    return text


def page(lang: str) -> None:
    report.configure(lang)
    words, n = PAGES[lang], report.numbers()
    if lang == "zh":                                   # only docs/ is published
        (DOCS / "figures" / "zh").mkdir(exist_ok=True)
        picture = Image.open(report.T["figures"][0] / "fig_framework_zh.png").convert("RGB")
        picture.resize((1800, round(picture.height * 1800 / picture.width)), Image.LANCZOS).save(DOCS / words["figure"], optimize=True)
    links = [words["report"], words["slides"], words["deck"], "notebooks/01_shenzhen_validation.html",
             "notebooks/02_milan_demo.html", "milan_map.html", "shenzhen_map.html", REPO,
             f"{REPO}/blob/main/{words['manual']}"]
    missing = [name for name in [*links[:7], words["figure"]] if not (DOCS / name).exists()]
    missing += [name for name in (words["manual"], words["readme"]) if not (report.ROOT / name).exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    other, label = words["other"]
    parts = [
        f"<!doctype html><html lang='{'zh-CN' if lang == 'zh' else 'en'}'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>PyRestore</title><style>{STYLE}</style></head><body>",
        f"<p class='switch'><a href='{other}'>{label}</a></p>",
        f"<h1>PyRestore</h1><p><b>{words['subtitle']}</b><br>{words['byline']}</p>",
        f"<p>{words['what']}</p>",
        f"<p>{words['use'].replace('{readme}', f'{REPO}/blob/main/' + words['readme'])}</p>",
        f"<figure><img src='{words['figure']}' alt='{words['subtitle']}'><figcaption>{words['caption']}</figcaption></figure>",
        f"<h2>{words['documents']}</h2><ul>",
        *[f"<li><a href='{link}'>{fill(item, n)}</a></li>" for link, item in zip(links, words["items"], strict=True)],
        f"</ul><h2>{words['results']}</h2><ul>",
        *[f"<li>{fill(point, n)}</li>" for point in words["points"]],
        f"</ul><h2>{words['licences']}</h2><p>{words['licence_text']}</p>",
        "</body></html>",
    ]
    (DOCS / words["file"]).write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("wrote", (DOCS / words["file"]).relative_to(report.ROOT))


if __name__ == "__main__":
    for language in PAGES:
        page(language)
