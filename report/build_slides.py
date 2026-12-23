"""Build the 10-slide presentation with speaker notes, in English or in Chinese.

    uv run --with python-docx --with python-pptx python report/build_slides.py              # English
    uv run --with python-docx --with python-pptx python report/build_slides.py --lang zh    # Chinese

The slides follow the report: the same terms, figure numbers and values. The values are read from
docs/results/ through the same function as the report (report/build_report.py). Each text is written
here once per language, ``tr(Chinese, English)``, so the two decks have the same ten slides.
The pictures of the slides are made beforehand by scripts/make_deck_figures.py (docs/figures/slides/
for English, report/zh/figures/slides/ for Chinese); this script places them and writes the text.
Text on the slides is 18 pt or larger (credits and page numbers 16 pt). Each slide has speaker notes
for about one minute. Output: PyRestore_Slides.pptx and .pdf in report/en/build/, or
PyRestore_Slides_zh.pptx and .pdf in report/zh/build/. With --publish the deck is also copied to docs/
as PyRestore.pptx (PyRestore_zh.pptx) and the PDF under its own name.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import build_report as report
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from pyrestore.manifest import load_manifest

LANG = report.language_argument(__doc__.splitlines()[0])
report.configure(LANG)
ROOT = report.ROOT
BUILD = report.BUILD
FIG = report.T["figures"][0] / "slides"            # the pictures of the slides, made by scripts/make_deck_figures.py
STEM = "PyRestore_Slides" + ("_zh" if LANG == "zh" else "")


def tr(zh, en):
    """The Chinese or the English version of a text, or of a size that depends on the length of the text."""
    return zh if LANG == "zh" else en


INK, GREY, BLUE, PALE = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x5F, 0x5F, 0x5F), RGBColor(0x00, 0x72, 0xB2), RGBColor(0xE1, 0xEE, 0xF7)
SOFT, WHITE = RGBColor(0xF1, 0xF1, 0xF1), RGBColor(0xFF, 0xFF, 0xFF)
W, H = 13.333, 7.5
LEFT, WIDE = 0.6, 12.13                            # left margin and width of the text area, in inches
LATIN, EAST = "Arial", "Heiti SC"
BODY, SMALL = 18, 16                               # point sizes: text, and credits or page numbers
REPO_URL = "https://github.com/GuojialeGeographer/2026GProject"
PAGE_URL = "https://guojialegeographer.github.io/2026GProject/"
MINUS = "\u2212"

ALL = report.numbers()
USED: dict[str, str] = {}


def n(key: str) -> str:
    """A value of the report, recorded as used on the slides or in the notes."""
    USED[key] = ALL[key]
    return ALL[key]


def manifest_message() -> str:
    """What PyRestore answers to a manifest without the latitude column: the package is called, the text is not copied."""
    table = pd.DataFrame({"capture_id": ["a"], "site_id": ["s"], "lon": [9.2], "image_path": ["a.jpg"]})
    try:
        load_manifest(table, check_files=False)
    except ValueError as error:
        return f"ValueError: {error}"
    raise RuntimeError("a manifest without lat was accepted")


# ------------------------------------------------------------------------------------------------- slides
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, lines, size=BODY, bold=False, colour=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=1.12, bullet=False, link=None, after=0.35, face=LATIN):
    """A text box. ``lines`` is a string, or a list of paragraphs; a paragraph may be a list of (text, bold) runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for margin in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, margin, Inches(0.02))
    if isinstance(lines, str):
        lines = [lines]
    for i, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.line_spacing = spacing
        parts = line if isinstance(line, list) else [(line, bold)]
        if bullet:                                   # a real paragraph bullet, so that its size does not follow the text font
            properties = paragraph._p.get_or_add_pPr()
            properties.set("marL", str(Inches(0.28))), properties.set("indent", str(-Inches(0.28)))
            bullet_font = etree.SubElement(properties, qn("a:buFont"))
            bullet_font.set("typeface", "Arial")
            etree.SubElement(properties, qn("a:buChar")).set("char", "\u2022")
        pieces = [(piece, is_bold, k) for content, is_bold in parts for k, piece in enumerate(content.split("\n"))]
        for content, is_bold, k in pieces:
            if k:                                    # "\n" inside a paragraph: a line break chosen by hand
                paragraph.add_line_break()
            run = paragraph.add_run()
            run.text = content
            run.font.size, run.font.bold, run.font.name = Pt(size), is_bold, face
            run.font.color.rgb = colour
            latin = run._r.get_or_add_rPr().find(qn("a:latin"))
            east = etree.SubElement(run._r.get_or_add_rPr(), qn("a:ea"))
            east.set("typeface", EAST)
            if latin is not None:
                latin.addnext(east)
            if link:
                run.hyperlink.address = link
        paragraph.space_after = Pt(size * after)
    return box


def new_slide(title: str, number: int, notes: str, credit: str | None = None):
    slide = prs.slides.add_slide(BLANK)
    text(slide, LEFT, 0.3, WIDE, 0.95, title, size=28, bold=True, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0)
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(LEFT), Inches(1.32), Inches(W - LEFT), Inches(1.32))
    line.line.color.rgb, line.line.width = BLUE, Pt(2)
    text(slide, W - 1.2, H - 0.5, 0.6, 0.35, str(number), size=SMALL, colour=GREY, align=PP_ALIGN.RIGHT)
    if credit:
        text(slide, LEFT, H - 0.5, WIDE - 0.8, 0.35, credit, size=SMALL, colour=GREY)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def picture(slide, name: str, x: float, y: float, width: float | None = None, height: float | None = None):
    kwargs = {}
    if width:
        kwargs["width"] = Inches(width)
    if height:
        kwargs["height"] = Inches(height)
    return slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), **kwargs)


def box(slide, x, y, w, h, fill=PALE, outline=BLUE, rounded=True):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shape.adjustments[0] = 0.08
    shape.shadow.inherit = False                 # no shadow from the default theme: PowerPoint reads this line,
    shape._element.find(qn("p:style")).find(qn("a:effectRef")).set("idx", "0")      # LibreOffice reads this one
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if outline is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb, shape.line.width = outline, Pt(1.25)
    return shape


def arrow(slide, x0: float, y0: float, x1: float, y1: float):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
    line.line.color.rgb, line.line.width = BLUE, Pt(2)
    head = etree.SubElement(line.line._get_or_add_ln(), qn("a:tailEnd"))
    head.set("type", "triangle"), head.set("w", "med"), head.set("len", "med")
    return line


def slides_pdf(deck: Path) -> Path:
    """The PDF of the deck. LibreOffice widens every boundary between Chinese and Latin text, also next to full-width
    punctuation, which PowerPoint does not do. So the deck is first saved as ODP, that spacing is switched off in the
    ODP, and the ODP is converted to PDF. On a machine without LibreOffice the deck is converted as it is."""
    office = shutil.which("soffice") or "/Applications/LibreOffice.app/Contents/MacOS/soffice"
    if not Path(office).exists():
        return report.to_pdf(deck)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        subprocess.run([office, f"-env:UserInstallation=file://{work / 'profile'}", "--headless", "--convert-to", "odp",
                        "--outdir", str(work), str(deck)], check=True, capture_output=True)
        plain, tight = work / deck.with_suffix(".odp").name, work / "tight" / deck.with_suffix(".odp").name
        tight.parent.mkdir()
        switched = 0
        with zipfile.ZipFile(plain) as source, zipfile.ZipFile(tight, "w") as target:
            for item in source.infolist():           # the order and the compression of the entries are kept
                data = source.read(item)
                if item.filename in ("styles.xml", "content.xml"):
                    switched += data.count(b'style:text-autospace="ideograph-alpha"')
                    data = data.replace(b'style:text-autospace="ideograph-alpha"', b'style:text-autospace="none"')
                target.writestr(item, data)
        if not switched and LANG == "zh":
            raise RuntimeError("the ODP does not name the spacing between Chinese and Latin text")
        shutil.copyfile(report.to_pdf(tight), deck.with_suffix(".pdf"))
    return deck.with_suffix(".pdf")


def say(*sentences: str) -> str:
    """Speaker notes: Chinese sentences are joined as they are, English ones with a space."""
    return ("" if LANG == "zh" else " ").join(sentences)


# 1 ------------------------------------------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
photo = picture(s, "s01_example_photo.jpg", 7.45, 0, height=H)
visible = Inches(W) - photo.left                       # keep the photo inside the slide: crop what would stick out
if photo.width > visible:
    photo.crop_right = 1 - visible / photo.width
    photo.width = visible
if LANG == "zh":
    text(s, LEFT, 0.75, 6.6, 2.4, ["基于街景图像的", "城市恢复性品质评估", "Python 工具箱"], size=36, bold=True, spacing=1.05)
    text(s, LEFT, 3.2, 6.5, 0.9, "Python toolbox for urban restorative quality assessment from street-view imagery", size=BODY, colour=GREY)
else:
    text(s, LEFT, 0.75, 6.6, 3.3, ["Python toolbox for", "urban restorative", "quality assessment from", "street-view imagery"],
         size=34, bold=True, spacing=1.05)
text(s, LEFT, 4.3, 6.5, 0.5, tr("PyRestore 项目演示稿", "PyRestore project presentation"), size=22, bold=True, colour=BLUE)
text(s, LEFT, 5.0, 6.6, 2.1, tr(["学生：Jiale Guo", "指导教师：Prof. Daniele Oxoli\n\u3000\u3000\u3000\u3000\u3000Prof. Lorenzo Gianquintieri",
                                 "054183 GeoInformatics Project，Politecnico di Milano"],
                                ["Student: Jiale Guo", "Supervisors: Prof. Daniele Oxoli,\nProf. Lorenzo Gianquintieri",
                                 "054183 GeoInformatics Project, Politecnico di Milano"]), size=BODY, colour=GREY, spacing=1.05)
shade = box(s, 7.45, H - 0.5, W - 7.45, 0.5, fill=INK, outline=None, rounded=False)
text(s, 7.6, H - 0.45, 5.6, 0.4, tr("照片：Jwslubbock，维基共享资源，CC BY-SA 3.0", "Jwslubbock, Wikimedia Commons, CC BY-SA 3.0"),
     size=SMALL, colour=WHITE)
s.notes_slide.notes_text_frame.text = tr(say(
    "各位老师好，我是 Jiale Guo。我汇报的项目是 PyRestore，一个基于街景图像评估城市恢复性品质的 Python 工具箱，",
    "指导教师是 Oxoli 老师和 Gianquintieri 老师。",
    "恢复性品质指街景让人感到可以放松、恢复精力的程度，",
    "用简版感知恢复性量表 PRS-11 的四个维度描述，即远离日常、连贯性、延展性和吸引力。",
    "汇报依次介绍研究背景、相关工作与项目创新、项目开发与软件设计、两个案例的结果和结论。"), say(
    "Good morning, professors. I am Jiale Guo. My project is PyRestore, a Python toolbox that assesses the restorative",
    "quality of urban streets from street-view imagery. My supervisors are Professor Oxoli and Professor Gianquintieri.",
    "Restorative quality is the extent to which a street view makes people feel that they can relax and recover.",
    "It is described by the four dimensions of the short Perceived Restorativeness Scale, PRS-11:",
    "being away, coherence, scope and fascination.",
    "I will cover the background, related work and project innovations, then the development and design of the software, the results of the two cases and the conclusions."))

# 2 -------------------------------------------------------------------------------------------- background
s = new_slide(tr("研究背景：城市居民的压力与街道环境的恢复作用", "Background: urban stress and the restorative role of streets"), 2, tr(say(
    "全球有超过 10 亿人受精神健康问题影响。图中蓝色部分是城市居民的两类压力源：",
    "一类来自社会经济方面，如工作负荷过重、失业和孤独；另一类来自环境，如空气污染、噪声和高温。",
    "例如，热浪期间因精神疾病就诊或住院的发生率比非热浪期间高 9.7%。",
    "橙色部分是压力带来的反应，涉及情绪、注意力、睡眠和身体。",
    "绿色部分表示环境也能提供恢复的机会：实验发现，经历压力后观看自然景观的人恢复得更快、更充分。",
    "街道是人们在城市中日常接触户外环境最多的场所之一。了解哪些街景让人放松通常依靠问卷，",
    "但每增加一个地点都要再请多人评价，难以覆盖整座城市。",
    "带坐标的街景图像可以扩大评估范围，前提是有便于处理新照片的软件，并且了解模型在未调查街区的预测能力。"), say(
    "More than 1 billion people worldwide live with a mental health condition.",
    "The blue part of the figure shows two groups of stressors for urban residents.",
    "One group is socio-economic, such as excessive workload, unemployment and loneliness.",
    "The other is environmental, such as air pollution, noise and heat.",
    "For example, rates of hospital visits or admissions for mental illness were 9.7% higher during heatwaves than in other periods.",
    "The orange part shows the effects of stress on mood, attention, sleep and the body.",
    "The green part shows that the environment can also offer opportunities for recovery.",
    "In an experiment, people who viewed natural scenes after a stressful experience recovered faster and more completely.",
    "Streets are among the outdoor settings that city dwellers encounter most in daily life.",
    "Learning which street views help people relax usually relies on questionnaires,",
    "but each additional location needs several raters, making a citywide survey difficult.",
    "Georeferenced street-view imagery can extend the assessment, provided that software handles new photos easily",
    "and we know how well models predict ratings in areas outside the survey.")),
    credit=tr("报告图 1。各项依据见报告 1.1 节。",
              "Figure 1 of the report. Sources are in Section 1.1."))
picture(s, tr("../stress_schematic_zh.png", "../stress_schematic.png"), LEFT, 1.7, height=4.7)
text(s, 9.9, 1.75, 2.85, 4.7, tr(["全球超过 10 亿人\n受精神健康问题影响", "问卷须逐处请多人\n评价，覆盖范围有限", "街景图像可以扩大\n评估范围"],
                                  ["More than 1 billion people live with a mental health condition",
                                   "Questionnaires need many raters at every site, so coverage is limited",
                                   "Street-view imagery can extend the assessment"]), size=BODY, bullet=True, after=0.8)

# 3 --------------------------------------------------------------------------------------- related work and innovation
s = new_slide(tr("相关工作与项目创新", "Related work and innovation"), 3, tr(say(
    "相关工作分为三类。第一类计算视觉指标，例如 Li 等人利用街景估算绿视率。",
    "第二类用图像预测恢复性评分：深圳、上海和广州的三项研究采用语义分割特征和随机森林，",
    "其中上海的研究随机抽取三分之二的已评分照片用于训练。",
    "Ma 和 Kwan 让视觉语言模型按 PRS-11 评分，按 80/20 随机划分数据。视觉语言模型下面简称 VLM。",
    "第三类是街景评估工具，如 SAGAI 和 StreetLens，任务是店面计数、人行道状况这类可以逐项核查的内容。",
    "本项目有三点创新。一是逐图关联，每张照片的视觉指标、VLM 评分和坐标保存在同一行。",
    "二是按城区检验，轮流留出整片城区，给出各组 R² 的配对差及区间。",
    f"三是开放案例，米兰的 {n('mi.n')} 张照片按 CC BY-SA 4.0 许可随仓库分发。"), say(
    "Related work falls into three groups. The first computes visual indicators.",
    "For example, Li and colleagues estimated the green view index from street views.",
    "The second predicts restorative ratings from images. Three studies in Shenzhen, Shanghai and Guangzhou used",
    "semantic segmentation features and random forests, and the Shanghai study drew two thirds of the rated photos at random for training.",
    "Ma and Kwan had a vision-language model score the PRS-11 dimensions and split the data 80/20 at random.",
    "I will call the vision-language model the VLM.",
    "The third group consists of street-view assessment tools such as SAGAI and StreetLens.",
    "Their tasks, such as counting shopfronts or grading pavement condition, can be checked item by item.",
    "This project has three innovations. The first is a photo-level link:",
    "the visual indicators, VLM scores and coordinates of each photo are stored in one row.",
    "The second is spatial validation. We hold out one spatial block at a time,",
    "and the paired differences in R² between feature sets are reported with intervals.",
    f"The third is an open case: the {n('mi.n')} Milan photos are distributed with the repository under CC BY-SA 4.0.")))
column, gap, top = 5.95, 0.23, 1.45
text(s, LEFT, top, column, 0.45, tr("已有工作", "Existing work"), size=20, bold=True, colour=GREY)
text(s, LEFT + column + gap, top, column, 0.45, tr("PyRestore", "PyRestore"), size=20, bold=True, colour=BLUE)
pairs = tr([
    ("视觉指标", "Li 等（2015）按颜色识别街景中的植被，用植被所占的画面比例估算绿视率。",
     "逐图关联", "每张照片的视觉指标、VLM 评分和坐标保存在同一行，可导出，也可在地图上对照原图。"),
    ("图像预测", "随机森林或 VLM 预测恢复性评分（Han、Lei、Kang 等；Ma 和 Kwan 2026），从已评分照片中划分训练集和测试集。",
     "按城区检验", "轮流留出整片城区，比较视觉指标、VLM 评分和两者合用，报告配对差及区间。"),
    ("评估工具", "SAGAI 抽样核对店面数量等预测结果。StreetLens 供研究者对照人工编码复核街道状况。",
     "开放案例", f"米兰 {n('mi.n')} 张照片按 CC BY-SA 4.0 许可随仓库分发，可复现从照片到地图的过程。"),
], [
    ("Visual indicators", "Li et al. (2015) identified vegetation in street views by colour and estimated the green view index from its share of the image.",
     "Photo-level link", "Visual indicators, VLM scores and coordinates of each photo are stored in one row, for export or for checking the photo on the map."),
    ("Image-based prediction", "Han, Lei and Kang each tested random forests on held-out photos. Ma and Kwan (2026) tested a VLM.",
     "Spatial validation", "Spatial blocks are held out in turn to compare visual indicators, VLM scores and both together, with paired differences and intervals."),
    ("Assessment tools", "SAGAI checks predictions such as shopfront counts on a sample. StreetLens lets researchers review street conditions against human coding.",
     "Open case", f"The {n('mi.n')} Milan photos are distributed with the repository under CC BY-SA 4.0, so the process from photos to a map can be reproduced."),
])
for k, (left_head, left_body, right_head, right_body) in enumerate(pairs):
    y = top + 0.5 + k * 1.66
    box(s, LEFT, y, column, 1.56, fill=SOFT, outline=None)
    box(s, LEFT + column + gap, y, column, 1.56)
    for x, head, body in ((LEFT, left_head, left_body), (LEFT + column + gap, right_head, right_body)):
        text(s, x + 0.18, y + 0.08, column - 0.36, 1.42, [[(head, True)], body], size=BODY, spacing=1.05, after=0.2)

# 4 --------------------------------------------------------------------- project development: aim and technical route
s = new_slide(tr("项目开发：目标与技术路线", "Project development: aim and workflow"), 4, tr(say(
    "本项目的目标是开发 PyRestore，把每张街景照片的视觉指标、VLM 评分和拍摄位置关联起来，",
    "并用人工评分检验预测能力。",
    "技术路线分六步：输入带坐标的照片；用语义分割计算三项视觉指标；由 VLM 按 PRS-11 的四个维度评分；",
    "把结果和坐标写入合并表的同一行；最后两步对应两个案例。",
    f"以图中的示例照片为例，分割模型把画面的 {n('ex.gvi.pct')}% 识别为植被，绿视率就是 {n('ex.gvi')}；VLM 给出的四维均值是 {n('ex.mean')}。",
    f"深圳的 {n('sz.matched')} 张照片有逐图人工评分，用于检验；米兰的 {n('mi.n')} 张开放照片随软件分发，用于演示。",
    "深圳案例考察三个问题：视觉指标与人工评分的关联有多强；预测未参与训练的城区时，",
    "VLM 评分能否比视觉指标获得更高的 R²；少量本地已评分照片能使预测改善多少。"), say(
    "The aim of the project is to develop PyRestore, which links the visual indicators, the VLM scores",
    "and the capture position of each street-view photo, and tests predictive ability against human ratings.",
    "The workflow has six steps. Georeferenced photos are the input. Semantic segmentation gives three visual indicators.",
    "The VLM scores the four PRS-11 dimensions. The results and the coordinates are written into the same row of the merged table.",
    "The last two steps correspond to the two cases.",
    f"For the example photo in the figure, the segmentation model identifies {n('ex.gvi.pct')}% of the image as vegetation,",
    f"so the green view index is {n('ex.gvi')}, and the mean of the four VLM scores is {n('ex.mean')}.",
    f"For validation, we used {n('sz.matched')} Shenzhen photos with human ratings.",
    f"The {n('mi.n')} open photos from Milan are distributed with the software and are used for demonstration.",
    "The Shenzhen case examines three questions: how strongly the visual indicators are related to the human ratings,",
    "whether VLM scores predict ratings in held-out areas better than visual indicators,",
    "and how much a small number of locally rated photos improves the prediction.")),
    credit=tr("报告图 2 的局部。示例照片：Jwslubbock，维基共享资源，CC BY-SA 3.0。",
              "Part of Figure 2 of the report. Example photo: Jwslubbock, Wikimedia Commons, CC BY-SA 3.0."))
text(s, LEFT, 1.47, WIDE, 0.45, tr("目标：把每张照片的视觉指标、VLM 评分与拍摄位置关联起来，并用人工评分检验预测能力。",
                                   "Aim: link the indicators, VLM scores and position of each photo, and validate against human ratings."),
     size=BODY)
steps = tr([("01", "输入数据", "照片和坐标", 1.45), ("02", "视觉指标", "语义分割", 1.38), ("03", "VLM 评分", "四个维度", 1.45),
            ("04", "合并数据表", "每张照片一行", 1.75),
            ("05", "与人工评分的检验", f"深圳 {n('sz.matched')} 张", 2.25), ("06", "空间分析与制图", f"米兰 {n('mi.n')} 张", 2.05)],
           [("01", "Input data", "photos, positions", 2.1), ("02", "Indicators", "segmentation", 1.7), ("03", "VLM scores", "four dimensions", 1.95),
            ("04", "Merged table", "a row per photo", 1.9),
            ("05", "Validation", f"Shenzhen, {n('sz.matched')}", 1.85), ("06", "Mapping", f"Milan, {n('mi.n')}", 1.25)])
between = (WIDE - sum(step[3] for step in steps)) / (len(steps) - 1)        # room for an arrow between two steps
x = LEFT
for k, (number, name, case, width) in enumerate(steps):
    box(s, x, 2.0, width, 1.22)
    text(s, x + 0.02, 2.0, width - 0.04, 1.22, [[(number, True)], [(name, True)], case], size=BODY, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, after=0.08)
    if k < len(steps) - 1:
        arrow(s, x + width + 0.05, 2.61, x + width + between - 0.05, 2.61)
    x += width + between
picture(s, "s03_route_blocks.png", LEFT, 3.38, width=WIDE)

# 5 ---------------------------------------------------------------------------------------------- system design
s = new_slide(tr("系统设计：一次 run_task 调用完成检查、计算、合并、比较和制图", "System design: one run_task call from input checks to maps"), 5, tr(say(
    "这一页是系统框图的简化版。用户提供照片清单、配置文件和任务文件，人工评分表可选。",
    "配置文件和任务文件分开，便于在不同数据集上沿用同一套评分规则。",
    "蓝色虚线框内是一次 run_task 调用执行的模块：先检查清单；再计算视觉指标并请 VLM 评分，",
    "评分结果存入缓存，只有缓存里没有的照片才发给外部的 VLM 服务；",
    "然后按照片标识合并各表；提供人工评分时做比较，最后制图。",
    "清单有误时，程序在计算前停止并提示修正；个别照片评分失败时，程序记录原因，继续处理其余照片。",
    "模型比较由框外的 benchmark.py 完成，以合并表为基础。",
    "项目说明细化为八项需求，报告表 2 逐项列出实现模块和验证方式。"), say(
    "This slide is a simplified version of the block diagram.",
    "The user supplies the photo manifest, the configuration file and the task file, and a table of human ratings is optional.",
    "The configuration file and the task file are kept apart, so that the same scoring rules can be reused on different datasets.",
    "The blue dashed frame contains the modules executed by one run_task call. The manifest is checked first.",
    "The visual indicators are then computed and the VLM is asked for scores.",
    "The scores are stored in a cache, and only photos that are not in the cache are sent to the external VLM service.",
    "The tables are then merged by photo identifier, the scores are compared with human ratings when these are supplied, and the map is drawn last.",
    "When the manifest is faulty, the program stops before any computation and asks for a correction.",
    "When the scoring of a single photo fails, the program records the reason and continues with the remaining photos.",
    "The model comparison is done by benchmark.py outside the frame, on the merged table.",
    "The project description was refined into eight requirements, and Table 2 of the report lists the module and the verification for each.")),
    credit=tr("报告图 6 的简化版。蓝色虚线框内是 run_task 调用的模块，橙色表示与人工评分的比较。",
              "Simplified from Figure 6. Dashed frame: modules called by run_task. Orange: comparison with human ratings."))
picture(s, "s05_block_diagram.png", LEFT, 1.55, width=WIDE)

# 6 ------------------------------------------------------------------------------------------------- interface
s = new_slide(tr("使用方式：在 notebook 中调用函数，输入有误时给出明确提示", "Use: one function call in a notebook, clear error messages"), 6, tr(say(
    "用户在 notebook 中使用工具。左上是米兰案例的一次调用：给出清单、任务文件和配置文件，",
    "这里读入已保存的视觉指标和 VLM 评分，所以不需要密钥。返回的合并表每张照片一行，每行带状态。",
    "下方是输入有误时的反馈：清单缺少纬度列，程序直接指出缺少 lat 列。",
    "仓库附两个 notebook，分别对应深圳的检验和米兰的演示，每一步之前都有说明。",
    "本机上传页面适合少量照片，一次默认最多 50 张，上限可在启动时调整，无需清单；整座城市的照片按清单批量处理，张数不限。无法读取的文件一律剔除。模糊或与已保留照片相距不足 50 米的照片默认剔除，用户可改为保留。计算视觉指标不需要密钥。设置密钥并勾选同意后，页面才把去除元数据的副本发给评分服务。重新评分的结果可能略有差别。",
    f"软件质量方面，八项需求通过 {n('check.tests')} 项自动测试、案例运行和结果对照加以核查。"), say(
    "Users work with the toolbox in a notebook. The upper left shows a call from the Milan case,",
    "with the manifest, the task file and the configuration file.",
    "Here the stored visual indicators and VLM scores are read in, so no key is needed.",
    "The merged table that is returned has one row per photo, and every row carries a status.",
    "Below is the feedback on invalid input: the manifest lacks the latitude column,",
    "and the program states directly that the column lat is missing.",
    "The repository contains two notebooks, one for the Shenzhen validation and one for the Milan demonstration,",
    "with an explanation before every step.",
    "The local upload page is meant for a small set: up to 50 photos at a time by default, without a manifest, and the limit can be changed at start-up.",
    "A whole city is processed in a batch from a manifest, with no limit on the number of photos.",
    "It excludes unreadable files and flags blurred photos and those taken less than 50 m from a retained photo.",
    "Users can choose to keep flagged photos. Computing the visual indicators needs no key.",
    "Only after a key has been set and the consent box ticked does the page send copies without metadata to the scoring service.",
    "Scores may differ slightly on a repeat run.",
    f"As for software quality, the eight requirements are verified by {n('check.tests')} automated tests, by running the cases and by comparing results.")),
    credit=tr("代码截图和提示保留软件的英文原文。", None))
picture(s, "s06_notebook_call.png", LEFT, 1.55, width=7.9)
text(s, 8.85, 1.55, 3.9, 3.4, tr(["输入：清单、任务文件\n和配置文件", "输出：每张照片一行的\n合并表，每行带状态",
                                  "两个 notebook 用已有表格\n复现两个案例，无需密钥",
                                  f"{n('check.tests')} 项自动测试和案例\n运行核查八项需求",
                                  "少量照片用本机网页，\n整座城市按清单批量处理"],
                                 ["Input: manifest, task file and configuration file", "Output: merged table, one row per photo with a status",
                                  "Two notebooks reproduce both cases without a key",
                                  f"{n('check.tests')} automated tests and two case runs check the requirements",
                                  "Web page for a few photos, manifest for a whole city"]), size=BODY, bullet=True, spacing=1.05, after=tr(0.5, 0.35))
text(s, LEFT, 5.15, WIDE, 0.42, tr("清单缺少纬度列时的提示", "Message for a manifest without the latitude column"), size=BODY, bold=True)
box(s, LEFT, 5.65, WIDE, 0.95, fill=RGBColor(0xFB, 0xE8, 0xDC), outline=None, rounded=False)
text(s, LEFT + 0.15, 5.65, WIDE - 0.3, 0.95, manifest_message(), size=BODY, bold=True, anchor=MSO_ANCHOR.MIDDLE, spacing=1.05, face="Courier New")

# 7 ------------------------------------------------------------------------------- Shenzhen 1: correlations
s = new_slide(tr("深圳结果（一）：与人工评分的相关", "Shenzhen results (1): correlation with human ratings"), 7, tr(say(
    "先看深圳的一致性比较。左图是三项视觉指标与人工评分四维均值的相关系数：",
    f"绿视率为 {n('t6.GVI.r')}，天空占比和围合度分别为 {n('t6.SVF.r')} 和 {n('t6.enclosure.r')}，三者都较弱。",
    f"右图是 VLM 评分与人工评分在各维度上的相关系数：四维均值为 {n('t7.mean.r')}；远离日常最高，为 {n('t7.away.r')}；",
    f"连贯性最低，为 {n('t7.coherence.r')}。",
    "需要注意，相关系数高并不表示分值接近。",
    f"远离日常的相关系数最高，但 VLM 评分的均值是 {n('t7.away.vlmmean')}，人工评分的均值是 {n('t7.away.humanmean')}，均值差的绝对值在四个维度中最大。",
    f"模型的评分也比较集中，VLM 评分的标准差只有人工评分标准差的 {n('t7.sdpct.min')}% 至 {n('t7.sdpct.max')}%。",
    "因此，相关系数只反映线性关联的强弱；预测能力要看下一页按城区分块的检验。"), say(
    "We start with the agreement in Shenzhen.",
    "The left panel shows the correlation of the three visual indicators with the mean of the four dimensions of the human ratings.",
    f"It is {n('t6.GVI.r')} for the green view index, and {n('t6.SVF.r')} and {n('t6.enclosure.r')} for sky share and enclosure. All three are weak.",
    "The right panel shows the correlation between VLM scores and human ratings by dimension.",
    f"It is {n('t7.mean.r')} for the mean of the four dimensions, highest for being away at {n('t7.away.r')},",
    f"and lowest for coherence at {n('t7.coherence.r')}.",
    "Note that a high correlation does not mean that the values are close.",
    f"Being away has the highest correlation, but the mean VLM score is {n('t7.away.vlmmean')} and the mean human rating is {n('t7.away.humanmean')},",
    "which is the largest absolute mean difference among the four dimensions.",
    f"The model scores are also more concentrated: the standard deviation of the VLM scores is only {n('t7.sdpct.min')}% to {n('t7.sdpct.max')}% of that of the human ratings.",
    "The correlation therefore reflects only the strength of the linear association.",
    "We tested how well the scores predict ratings in held-out areas.")),
    credit=tr(f"深圳 {n('t7.n')} 张照片；横线为 95% 区间。人工评分：Ma 和 Kwan（2026）。报告表 9、表 10。",
              f"{n('t7.n')} Shenzhen photos; lines are 95% intervals. Human ratings: Ma and Kwan (2026). Tables 9 and 10 of the report."))
picture(s, "s07_correlations.png", LEFT, 1.42, width=12.1)
text(s, LEFT, 5.8, WIDE, 1.1, tr([f"远离日常的相关系数最高，均值差的绝对值也最大：VLM 评分均值 {n('t7.away.vlmmean')}，人工评分均值 {n('t7.away.humanmean')}。",
                                  f"四个维度上，VLM 评分的标准差为人工评分标准差的 {n('t7.sdpct.min')}% 至 {n('t7.sdpct.max')}%。"],
                                 [f"Being away: highest correlation, largest absolute mean difference (VLM {n('t7.away.vlmmean')} vs human {n('t7.away.humanmean')}).",
                                  f"Across the four dimensions, the SD of the VLM scores is {n('t7.sdpct.min')}% to {n('t7.sdpct.max')}% of that of the human ratings."]),
     size=BODY, bullet=True, spacing=1.05)

# 8 ---------------------------------------------------------------- Shenzhen 2: held-out blocks and the prior
s = new_slide(tr("深圳结果（二）：留出城区的预测与先验知识的作用", "Shenzhen results (2): held-out blocks and prior knowledge"), 8, tr(say(
    f"第二组结果是留出城区的预测。{n('t7.n')} 张照片按经度分为五个城区块，每次留出一块，用其余四块拟合岭回归。",
    f"左图中，仅用三项视觉指标时 R² 为 {n('t8.cv.ridge.r2')}；改用四项 VLM 评分后为 {n('t8.vlm.ridge.r2')}，",
    f"高出 {n('d.vlm-cv.ridge').lstrip('+')}，配对差的 95% 区间不含零。",
    f"先验评分是训练区内相似照片的人工评分均值，与 VLM 评分合用时 R² 升至 {n('t8.vlmprior.ridge.r2')}；",
    f"每个训练块只保留 {n('few.n80.perblock')} 张已评分照片时，R² 的中位数也由 {n('few.n80.vlm')} 升至 {n('few.n80.both')}。",
    "右图是另一项试验，模型读的是街景的文字描述：",
    f"只读目标街景的描述时 R² 为 {n('t8.text.ridge.r2')}，在提示词中加入相似照片的描述与人工评分后为 {n('t8.textprior.ridge.r2')}。",
    "这一组的输入与左图不同，只在组内比较。",
    "Ma 和 Kwan 报告的 0.760 来自随机划分，不宜与这里的结果直接比较。"), say(
    "How well do the models predict human ratings in held-out areas?",
    f"The {n('t7.n')} photos are divided by longitude into five spatial blocks. Each block is held out in turn, and ridge regression is fitted on the other four.",
    f"In the left panel, R² is {n('t8.cv.ridge.r2')} with the three visual indicators alone and {n('t8.vlm.ridge.r2')} with the four VLM scores,",
    f"which is {n('d.vlm-cv.ridge').lstrip('+')} higher, and the 95% interval of the paired difference excludes zero.",
    "The prior rating is the mean human rating of similar photos in the training blocks.",
    f"Used together with the VLM scores, it raises R² to {n('t8.vlmprior.ridge.r2')}.",
    f"When only {n('few.n80.perblock')} rated photos are retained in each training block, the median R² still rises from {n('few.n80.vlm')} to {n('few.n80.both')}.",
    "The right panel shows a separate experiment in which the model reads text descriptions of the street views.",
    f"R² is {n('t8.text.ridge.r2')} when only the description of the target street view is read,",
    f"and {n('t8.textprior.ridge.r2')} after the descriptions and human ratings of similar photos are added to the prompt.",
    "The inputs of this group differ from those of the left panel, so comparisons are made within the group only.",
    "The 0.760 reported by Ma and Kwan comes from a random split and is not directly comparable with the results here.")),
    credit=tr(f"岭回归；五个城区块轮流留出，每块 {n('anchor.blocksize')} 张；横线为 95% 区间。报告表 11、表 12、图 14。",
              f"Ridge regression; five blocks of {n('anchor.blocksize')} photos held out in turn; lines are 95% intervals. Report Tables 11, 12, Figure 14."))
picture(s, "s08_prediction.png", LEFT, 1.42, width=12.1)
text(s, LEFT, 5.8, WIDE, 1.1, tr([f"VLM 评分的 R² 比视觉指标高 {n('d.vlm-cv.ridge').lstrip('+')}（95% 区间 {n('d.vlm-cv.ridge.lo')} 至 {n('d.vlm-cv.ridge.hi')}）。",
                                  f"每个训练块保留 {n('few.n80.perblock')} 张已评分照片时，加入先验评分前后的 R² 中位数为 {n('few.n80.vlm')} 和 {n('few.n80.both')}。"],
                                 [f"R² is {n('d.vlm-cv.ridge').lstrip('+')} higher with VLM scores than with visual indicators (95% interval {n('d.vlm-cv.ridge.lo')} to {n('d.vlm-cv.ridge.hi')}).",
                                  f"{n('few.n80.perblock')} rated photos per training block: the prior rating raises the median R² from {n('few.n80.vlm')} to {n('few.n80.both')}."]),
     size=BODY, bullet=True, spacing=1.05)

# 9 ---------------------------------------------------------------------------------------------------- Milan
s = new_slide(tr(f"米兰案例：{n('mi.n')} 张开放街景照片从清单到交互地图", f"Milan case: {n('mi.n')} open photos from manifest to interactive map"), 9, tr(say(
    "第二个案例位于米兰 Porta Venezia 与 Giardini Indro Montanelli 公园一带。",
    f"{n('mi.n')} 张照片来自开放平台 KartaView 的同一次行车，按 CC BY-SA 4.0 许可随仓库分发。",
    "左边是按 VLM 四维均值着色的地图，虚线是公园的轮廓，较亮的点沿公园南缘分布。",
    f"公园边缘 {n('mi.n.park')} 张照片的四维均值平均为 {n('mi.park.score')}，街道 {n('mi.n.street')} 张为 {n('mi.street.score')}。",
    "右边是交互地图的弹出框：点击四维均值最高的点，可以看到原图、各维度评分、三项视觉指标、署名和来源链接。",
    f"这张照片的四维均值为 {n('mi.top.score')}。",
    "这些分值是模型的估计，研究者可以据此对照照片与评分，选择值得实地走访的街道。"), say(
    "The second case lies around Porta Venezia and the park Giardini Indro Montanelli in Milan.",
    f"The {n('mi.n')} photos come from a single drive on the open platform KartaView and are distributed with the repository under CC BY-SA 4.0.",
    "On the left is the map coloured by the mean of the four VLM scores.",
    "The dashed line is the outline of the park, and the brighter points lie along its southern edge.",
    f"The average across all four dimensions is {n('mi.park.score')} for the {n('mi.n.park')} park-edge photos and {n('mi.street.score')} for the {n('mi.n.street')} street photos.",
    "On the right is the pop-up of the interactive map. A click on the point with the highest mean shows the original photo,",
    "the score of each dimension, the three visual indicators, the attribution and the source link.",
    f"The mean of the four VLM scores of this photo is {n('mi.top.score')}.",
    "These scores are model estimates. Researchers can use them to compare photos and scores and to select streets that merit a field visit.")),
    credit=tr("照片 \u00a9 KartaView 贡献者，CC BY-SA 4.0；底图和公园轮廓 \u00a9 OpenStreetMap 贡献者。",
              "Photos \u00a9 KartaView contributors, CC BY-SA 4.0; base map and park outline \u00a9 OpenStreetMap contributors."))
picture(s, "s09_milan_map.png", LEFT + 0.2, 1.45, width=5.2)
popup = picture(s, "s09_popup.jpg", 7.0, 1.52, height=4.88)
popup.line.color.rgb, popup.line.width = RGBColor(0xB0, 0xB0, 0xB0), Pt(1)
text(s, LEFT + 0.2, 6.47, 6.0, 0.4, tr(f"公园边缘 {n('mi.n.park')} 张平均 {n('mi.park.score')}，街道 {n('mi.n.street')} 张平均 {n('mi.street.score')}",
                                         f"Mean: park edge ({n('mi.n.park')}) {n('mi.park.score')}, street ({n('mi.n.street')}) {n('mi.street.score')}"), size=BODY)
text(s, 7.0, 6.47, 5.6, 0.4, tr("点击点位，可对照原图、评分和署名", "A click shows the photo, scores and credit"), size=BODY)

# 10 ---------------------------------------------------------------------- conclusions, limitations and the SDGs
s = new_slide(tr("结论、局限与可持续发展目标", "Conclusions, limitations and Sustainable Development Goals"), 10, tr(say(
    f"总结三点。第一，在深圳的 {n('sz.matched')} 张照片中，三项视觉指标与人工评分的相关都较弱，单用它们预测留出城区时 R² 为 {n('t8.cv.ridge.r2')}。",
    f"第二，改用四项 VLM 评分后，R² 提高到 {n('t8.vlm.ridge.r2')}。",
    f"第三，再加入训练区内相似照片的人工评分，R² 升至 {n('t8.vlmprior.ridge.r2')}。",
    "因此，PyRestore 的地图适合用来选择实地走访和问卷调查的地点；规划人员可以从分值较低的街景入手，经实地核实后，考虑先改善哪些街道的绿化和步行空间。",
    "局限有四点：检验只依据深圳的一次调查；评分采用固定的模型和提示词；",
    "先验知识依赖本地已有的人工评分；两个案例的资料各有缺口。",
    "项目对应三个可持续发展目标：目标 3，帮助公共卫生研究者安排居民问卷；",
    "目标 9，代码以 MIT 许可开放，机构和企业可以复用；",
    "目标 11，评分标在交互地图上，供规划人员选取待踏勘的路段。",
    "代码仓库和项目页面的链接在页面下方。谢谢各位老师。"), say(
    f"Three points in summary. First, across the {n('sz.matched')} Shenzhen photos, the three visual indicators are only weakly correlated",
    f"with the human ratings, and predicting held-out blocks from them alone gives an R² of {n('t8.cv.ridge.r2')}.",
    f"Second, with the four VLM scores, R² increases to {n('t8.vlm.ridge.r2')}.",
    f"Third, adding the human ratings of similar photos in the training blocks raises R² to {n('t8.vlmprior.ridge.r2')}.",
    "The maps of PyRestore are therefore suited to choosing places for field visits and questionnaire surveys.",
    "Planners can start from low-scoring views, check them on site and consider where to improve greenery and pedestrian space first.",
    "There are four limitations. The validation rests on a single survey in Shenzhen. The scores use fixed models and prompts.",
    "The prior knowledge depends on human ratings that already exist locally. And the data of both cases have gaps.",
    "The project relates to three Sustainable Development Goals. For Goal 3, it helps public health researchers plan resident questionnaires.",
    "For Goal 9, the code is open under the MIT licence and can be reused by institutions and companies.",
    "For Goal 11, the scores are placed on an interactive map from which planners can select street segments for site visits.",
    "The links to the repository and the project page are at the bottom of the slide. Thank you.")))
columns = tr([
    ("结论", [f"视觉指标与人工评分的相关\n较弱，绿视率 r = {n('t6.GVI.r')}",
              f"留出城区的 R²：视觉指标\n{n('t8.cv.ridge.r2')}，VLM 评分 {n('t8.vlm.ridge.r2')}，\n加入先验评分后 {n('t8.vlmprior.ridge.r2')}",
              "地图用于选择实地走访\n和问卷调查的地点"]),
    ("局限", ["检验只依据深圳的一次调查", "各组评分采用固定的模型\n和提示词", "先验知识依赖本地已有的\n人工评分",
              "米兰照片缺少人工评分"]),
    ("可持续发展目标", ["目标 3：估计街景的恢复性\n品质，辅助安排居民问卷", "目标 9：开放的 Python 包，\n机构和企业可复用",
                        "目标 11：评分标在交互\n地图上，供规划踏勘"]),
], [
    ("Conclusions", [f"Visual indicators correlate weakly with human ratings; green view index r = {n('t6.GVI.r')}",
                     f"Held-out R²: visual indicators {n('t8.cv.ridge.r2')}, VLM scores {n('t8.vlm.ridge.r2')}, with prior rating {n('t8.vlmprior.ridge.r2')}",
                     "Maps help choose places for field visits and surveys"]),
    ("Limitations", ["Validation rests on one survey in Shenzhen", "Fixed model and prompt for each set of scores",
                     "Prior knowledge needs local human ratings", "No human ratings for the Milan photos"]),
    ("SDGs", ["Goal 3: estimates of restorative quality help plan resident surveys",
                "Goal 9: open Python package, reusable by institutions and companies",
                "Goal 11: interactive score map for planners' site visits"]),
])
width, gap, tall = 3.9, 0.215, tr(3.35, 3.6)
for k, (head, items) in enumerate(columns):
    x = LEFT + k * (width + gap)
    box(s, x, 1.6, width, tall, fill=PALE if k == 0 else SOFT, outline=BLUE if k == 0 else None)
    text(s, x + 0.18, 1.7, width - 0.36, 0.45, head, size=tr(20, 18), bold=True, colour=BLUE)
    text(s, x + 0.18, 2.25, width - 0.36, tall - 0.75, items, size=BODY, bullet=True, spacing=1.05, after=tr(0.7, 0.45))
label = tr(1.6, 1.9)                               # width of the two labels in front of the links
text(s, LEFT, 5.4, label, 0.4, tr("代码仓库", "Repository"), size=BODY, bold=True)
text(s, LEFT + label, 5.4, 10.0, 0.4, REPO_URL, size=BODY, colour=BLUE, link=REPO_URL)
text(s, LEFT, 5.95, label, 0.4, tr("项目页面", "Project page"), size=BODY, bold=True)
text(s, LEFT + label, 5.95, 10.0, 0.4, PAGE_URL, size=BODY, colour=BLUE, link=PAGE_URL)

properties = prs.core_properties          # the file names its real title and author, not the library defaults
properties.title = tr("PyRestore：基于街景图像的城市恢复性品质评估 Python 工具箱",
                      "PyRestore: Python toolbox for urban restorative quality assessment from street-view imagery")
properties.author = properties.last_modified_by = "Jiale Guo"
properties.subject = "054183 GeoInformatics Project, Politecnico di Milano"
properties.comments = ""
properties.keywords = tr("街景图像, 恢复性品质, 视觉语言模型", "street-view imagery, restorative quality, vision-language model")
properties.created = properties.modified = datetime.now(timezone.utc).replace(microsecond=0)
out = BUILD / f"{STEM}.pptx"
prs.save(out)
(BUILD / "numbers_slides.json").write_text(json.dumps(dict(sorted(USED.items())), indent=1, ensure_ascii=False))
pdf = slides_pdf(out)
report.publish(out, "PyRestore_zh.pptx" if LANG == "zh" else "PyRestore.pptx")
report.publish(pdf)
print("saved", out.relative_to(ROOT), "with", len(prs.slides), "slides;", pdf.name)
