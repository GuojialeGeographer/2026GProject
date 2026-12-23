"""Compare every decimal number in the report, the slides and the speaker notes with the result tables.

    uv run --with python-docx --with python-pptx python report/check_numbers.py              # English
    uv run --with python-docx --with python-pptx python report/check_numbers.py --lang zh    # Chinese

Run it after build_report.py and build_slides.py of the same language.

A number passes if the same value, at the same number of decimals, can be computed from a file in
docs/results/ or data/ (directly or as a rounding of a table cell), or if it is on the short list
of fixed values below, each with its reason. Anything else is listed as unmatched and must be
looked at by hand. Needs pdftotext (poppler). Output: number_check.md in report/en/build/ or report/zh/build/.
"""
from __future__ import annotations

import re
import subprocess
from importlib import metadata
from pathlib import Path

import build_report as report
import pandas as pd
from build_report import MEASURED, RESULTS, ROOT, numbers
from pptx import Presentation

FIXED = {
    "0.05": "size of the resampling cells in degrees",
    "0.0": "lower end of the scale in the prompt; axis tick", "1.0": "upper end of the scale in the prompt",
    "0.1": "axis tick", "0.2": "axis tick", "0.3": "axis tick", "0.4": "axis tick", "0.5": "axis tick; half of the scale",
    "0.25": "axis tick", "0.75": "axis tick", "-0.1": "axis tick", "-0.2": "axis tick", "-0.4": "axis tick",
    "0.30": "colour range of the Milan maps", "0.45": "colour range of the Milan maps", "0.60": "colour range of the Milan maps",
    "1.1": "version of the task file", "2.0": "BPMN 2.0", "3.0": "CC BY-SA 3.0", "4.0": "CC BY-SA 4.0",
    "3.10": "Python 3.10 or newer", "2.5": "percentile 2.5", "97.5": "percentile 97.5",
    "0.225": "Ma and Kwan (2026), Table 2 and abstract: test R2 of their best random forest",
    "0.760": "Ma and Kwan (2026): VLM with prior knowledge", "0.368": "Ma and Kwan (2026): VLM without prior knowledge",
    "11.7": "SDG target 11.7", "0.00": "enclosure of the photo in the pop-up, 0.003 at two decimals",
    "3.7": "model name Claude-3.7-Sonnet", "5.4": "model name gpt-5.4-mini",
    "9.7": "Thompson et al. (2023): more mental health presentations during heatwaves, in per cent",
}
WHOLE_NUMBERS = [
    ("465, 566, 7,307, 101", "data/shenzhen/matching_report.csv (placeholders sz.*)"),
    ("59, 13, 46", "docs/results/milan_indicators.csv (placeholders mi.n*)"),
    ("271, 12", "data/milan/selection_log.json (placeholders mi.candidates, mi.blurred)"),
    ("69 cells, 2,000 resamples, 93 per block", "docs/results/check_anchors.json (placeholders anchor.*)"),
    ("933 images", "docs/results/check_extractor_other_batch.csv (placeholder other.n)"),
    ("69 requests, 59 first requests, 152 seconds", "docs/results/milan_vlm_run_record.json (placeholders run.*)"),
    ("82 images near a block boundary", "docs/results/check_boundary_buffer.csv (placeholder buf.n)"),
    ("40, 80, 120, 240 rated images per fold; 20 per block; 30 draws; 21 and 30 draws", "docs/results/check_fewer_rated_images.csv (placeholders few.*)"),
    ("about 100 rated images", "between the 80 and 120 of docs/results/check_fewer_rated_images.csv"),
    ("k = 10 in 4 folds, 20 in 1 fold", "docs/results/table8_chosen_settings.csv (placeholders prior.k.*)"),
    ("372 training images", "four blocks of 93"),
    ("penalties 32 or 100, 3 or 10", "docs/results/table8_chosen_settings.csv"),
    ("13 penalty values, 300 trees, leaf sizes 1, 5, 15; k from 2, 5, 10, 20, 40", "pyrestore/benchmark.py"),
    ("8 nearest neighbours, 999 permutations, at least 9 valid scores", "tasks/prs11.yaml, pyrestore/map.py, pyrestore/pipeline.py"),
    ("1024 pixels, 800 tokens", "config/milan.yaml"),
    ("800 m, 50 m, 60 m, 5 sequences", "data/milan/selection_log.json, data/milan/SOURCE.md"),
    ("30 to 104 positions for the other options, 28 for February 2017", "data/milan/selection_options.csv, rows at 800 m"),
    ("19 classes", "id2label of the SegFormer model, data/example/segmentation_id2label.json"),
    ("vectors of length 512", "data/shenzhen/clip_image_vectors.npz"),
    ("122 residents aged 19 to 43, at least 20 ratings per image, 24 features, 80/20 split", "Ma and Kwan (2026)"),
    ("93 tests with dev and app, including 7 upload page tests", "pytest --collect-only"),
    ("at most 50 photos per upload; port 8501 is the default of Streamlit", "upload_app.py (MAX_PHOTOS)"),
    ("upload page: photos closer than 50 m are proposed for leaving out", "pyrestore/manifest.py (SPACING_M)"),
    ("3,720 scores of descriptions from 3,580 different prompts", "docs/results/text_prior_run_record.json (placeholders tp.*)"),
    ("10 similar images in the prompt; 5 and 20 as a check", "scripts/shenzhen_text_prior.py"),
    ("8 seconds for 59 photos", "scripts/milan_03_cv.py, measured 7.8 s"),
    ("more than 600 studies", "Biljecki and Ito (2021)"),
    ("about 440,000 images; 25 volunteers, 50 images each", "Han et al. (2023), read in the full text"),
    ("about 160,000 images; 30 participants, about 500 images", "Lei et al. (2025), read in the full text"),
    ("1,516 positions; 200 images; about 260 valid questionnaires", "Kang et al. (2025), read in the full text"),
    ("more than 1 billion people with a mental health condition", "WHO, World mental health today (2025)"),
    ("210 million geotagged Weibo posts (2.1 亿 in the Chinese text) from 144 Chinese cities in 2014", "Zheng et al. (2019), abstract"),
    ("millions of people who visited parks in Shanghai", "Xiao et al. (2019), abstract"),
    ("about one in six people affected by loneliness", "WHO Commission on Social Connection (2025)"),
    ("seasonal affective disorder: prevalence about 5%", "Kim et al. (2025), abstract"),
    ("9 sources of stress and 4 kinds of effects", "Figure 1 of the report (stress_schematic)"),
    ("10 Milan photos scored twice", "docs/results/milan_vlm_repeat_10_photos.csv (placeholders rep.*)"),
    ("8 requirements, 4 use cases", "Tables 2 and 7 of the report"),
    ("7 modules imported by pipeline, 2 imports among the other modules", "pyrestore/pipeline.py, pyrestore/vlm.py, pyrestore/map.py"),
    ("4 checks before a photo is sent; cache key of 4 parts", "pyrestore/vlm.py, pyrestore/cache.py"),
    ("hashes of 16 and 64 hexadecimal digits", "pyrestore/vlm.py, pyrestore/pipeline.py"),
    ("the prior of a training photo is searched in the other 3 training blocks", "pyrestore/benchmark.py"),
]
COORDINATES = re.compile(r"^(9\.\d{3}|45\.\d{3}|113\.\d|114\.\d|22\.\d|9\.\d{5}|45\.\d{5})$")
WORDS = {
    "en": {"title": "# Number check: English report, slides and speaker notes against the result tables",
           "intro": "Every decimal number is checked. A number that can be computed from a file in docs/results/ or data/ at the same "
                    "number of decimals counts as matched. Fixed values (axis ticks, colour ranges, version numbers, numbers of the "
                    "original papers) are listed separately. Anything else is unmatched and must be looked at by hand.",
           "notes": "Speaker notes (PPTX)", "found": "Decimal numbers found", "matched": "Matched with a value from the result tables",
           "fixed": "Fixed values", "unmatched": "Unmatched", "fixed_header": "| Fixed value | Count | Reason |",
           "unmatched_header": "| Page | Unmatched number |", "whole": "## Whole numbers in the text",
           "whole_intro": "Whole numbers are outside the automatic check above; each was compared with its source.",
           "whole_header": "| Number | Source |"},
    "zh": {"title": "# 数字核对：中文报告、演示稿和备注对照结果表",
           "intro": "小数逐个核对：能由 docs/results/ 或 data/ 中的文件按相同小数位数算出，记为相符；"
                    "属于下表固定值（坐标轴刻度、色标范围、版本号、原论文数字等）的另列；其余列为未匹配，需人工查看。",
           "notes": "演示稿备注（PPTX）", "found": "找到的小数", "matched": "与结果表算出的值相符",
           "fixed": "固定值", "unmatched": "未匹配", "fixed_header": "| 固定值 | 次数 | 原因 |",
           "unmatched_header": "| 页 | 未匹配的数 |", "whole": "## 正文里的整数",
           "whole_intro": "整数不在上面的自动核对范围内，逐个对照了来源。", "whole_header": "| 数 | 来源 |"},
}


def table_values() -> set[str]:
    values: set[str] = set()
    for value in list(numbers().values()) + list(MEASURED.values()):
        values.add(value.replace("\u2212", "-").replace("+", "").replace(",", ""))
    files = list(RESULTS.glob("*.csv")) + list((ROOT / "data" / "example").glob("*.csv"))
    files += [ROOT / "data" / "milan" / "cv_features.csv", ROOT / "data" / "milan" / "vlm_scores.csv"]
    for path in files:
        table = pd.read_csv(path)
        for column in table.select_dtypes("number").columns:
            for cell in table[column].dropna().unique():
                for decimals in (1, 2, 3):
                    values.add(f"{cell:.{decimals}f}")
                values.add(f"{100 * cell:.1f}")
                values.add(f"{100 * cell:.0f}")
    for distribution in metadata.distributions():          # versions in the table of tools
        values.add(".".join(distribution.version.split(".")[:2]))
    return values


def numbers_in(text: str) -> list[str]:
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\b\d+\.\d+\.\d+(\.\d+)?\b", " ", text)                      # software versions
    text = re.sub(r"\d+\.\d+\s*(?:至|到|和|、)\s*\d+\.\d+\s*节", " ", text)        # ranges of sections, Chinese
    text = re.sub(r"\d+\.\d+\s*节", " ", text)                                  # references to sections, Chinese
    text = re.sub(r"Sections?\s+\d+\.\d+(?:(?:\s*,\s*|\s+(?:to|and)\s+)\d+\.\d+)*", " ", text)      # the same in English
    text = re.sub(r"^\s*\d\.\d\s+\S.*$", " ", text, flags=re.M)                  # section headings and contents lines
    text = re.sub(r"Python\s*3\.\d+", " ", text)
    found = re.findall(r"(?<![\w.])[\u2212+-]?\d+\.\d+(?![\w.]*\d)", text)
    return [value.replace("\u2212", "-").lstrip("+") for value in found]


def pdf_pages(pdf: Path) -> list[str]:
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    return text.split("\f")


def main() -> None:
    lang = report.language_argument(__doc__.splitlines()[0])
    report.configure(lang)
    build, stem, words = report.BUILD, report.STEM, WORDS[lang]
    colon = "：" if lang == "zh" else ": "
    slides = stem.replace("Report", "Slides")
    heading = rf"^\s*{report.T['references']}\s*$"
    allowed = table_values()
    lines = [words["title"], "", words["intro"], ""]
    total_unmatched = 0
    notes = "\n".join(slide.notes_slide.notes_text_frame.text for slide in Presentation(str(build / f"{slides}.pptx")).slides)
    sources = [(f"{stem}.pdf", pdf_pages(build / f"{stem}.pdf")), (f"{slides}.pdf", pdf_pages(build / f"{slides}.pdf")),
               (words["notes"], [notes])]
    for name, pages in sources:
        found, stop = [], False
        for page_number, page in enumerate(pages, 1):                           # page by page, stopping at the references
            if stop:
                break
            if re.search(heading, page, re.M):
                page, stop = page[: re.search(heading, page, re.M).start()], True
            found += [(page_number, value) for value in numbers_in(page)]
        matched = [item for item in found if item[1] in allowed]
        fixed = [item for item in found if item[1] not in allowed and (item[1] in FIXED or COORDINATES.match(item[1]))]
        unmatched = [item for item in found if item not in matched and item not in fixed]
        total_unmatched += len(unmatched)
        lines += [f"## {name}", "", f"- {words['found']}{colon}{len(found)}", f"- {words['matched']}{colon}{len(matched)}",
                  f"- {words['fixed']}{colon}{len(fixed)}", f"- {words['unmatched']}{colon}{len(unmatched)}", ""]
        if fixed:
            counts: dict[str, int] = {}
            for _, value in fixed:
                counts[value] = counts.get(value, 0) + 1
            lines += [words["fixed_header"], "|---|---|---|"]
            lines += [f"| {value} | {count} | {FIXED.get(value, 'coordinate on a map frame')} |"
                      for value, count in sorted(counts.items())]
            lines.append("")
        if unmatched:
            lines += [words["unmatched_header"], "|---|---|"] + [f"| {page} | {value} |" for page, value in unmatched] + [""]
    lines += [words["whole"], "", words["whole_intro"], "", words["whole_header"], "|---|---|"]
    lines += [f"| {number} | {source} |" for number, source in WHOLE_NUMBERS]
    (build / "number_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(line for line in lines if line.startswith(("## ", "- "))))
    print("TOTAL UNMATCHED:", total_unmatched)


if __name__ == "__main__":
    main()
