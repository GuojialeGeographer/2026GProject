"""Language switch shared by the scripts that draw the report figures.

Every figure script takes ``--lang en`` (the default) or ``--lang zh``. The English figures keep
their names in docs/figures/. The Chinese ones are the same drawings with Chinese labels: they go
to report/zh/figures/ with ``_zh`` added to the name, and the scripts then only read the stored
tables, so no result file changes. ``--out`` sends the figures of a run to another folder.
Column, function, class and file names are never translated.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = {"en": ROOT / "docs" / "figures", "zh": ROOT / "report" / "zh" / "figures"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lang", choices=["en", "zh"], default="en", help="language of the labels (default: en)")
    parser.add_argument("--out", type=Path, default=None,
                        help="folder for the figures (default: docs/figures, or report/zh/figures with --lang zh)")


def target(name: str, lang: str, out: Path | None = None) -> Path:
    """Path of a figure without the file extension, e.g. .../fig08_vlm_vs_human_zh."""
    folder = Path(out) if out is not None else FOLDER[lang]
    folder.mkdir(parents=True, exist_ok=True)
    return folder / (name if lang == "en" else f"{name}_zh")
