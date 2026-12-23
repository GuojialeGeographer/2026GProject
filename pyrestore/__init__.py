"""PyRestore: street-view images in, one table of CV features and VLM scores out.

For every image in a manifest PyRestore computes physical scene shares with SegFormer (green view
index, sky share, enclosure) and asks a vision-language model for restorative-quality scores
defined in a task file (``tasks/prs11.yaml``). It joins both by image, can compare the scores with
human ratings, and writes a CSV, a GeoPackage and an interactive map.
"""

__version__ = "0.3.0"

from .config import load_config
from .manifest import load_manifest
from .pipeline import run_task
from .vlm import load_task

__all__ = [
    "load_config",
    "load_manifest",
    "load_task",
    "run_task",
]
