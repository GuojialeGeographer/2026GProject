"""Shenzhen: how the sky share relates to the road and vegetation shares in the source table.

    uv run python scripts/shenzhen_sky_check.py /path/to/VLM_restorative-quality/ground_truth.csv

The road share is a column of the source table of Ma and Kwan (2026) and is not part of
data/shenzhen/, so this check needs their file. The 465 images of this project are found by the
coordinates in the file names, rounded to five decimals, as in data/shenzhen/matching_report.csv.
Output: docs/results/check_sky_road_vegetation.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def key(name: str) -> tuple[str, str]:
    """Longitude and latitude of a file name such as 201311_113.83272_22.58893.png, at five decimals."""
    _, lon, lat = Path(name).stem.split("_")[:3]
    return f"{float(lon):.5f}", f"{float(lat):.5f}"


def main() -> None:
    source = pd.read_csv(sys.argv[1])
    wanted = {key(name) for name in pd.read_csv(ROOT / "data" / "shenzhen" / "manifest.csv")["capture_id"]}
    table = source[[key(name) in wanted for name in source["image"]]]
    if len(table) != len(wanted):
        raise SystemExit(f"matched {len(table)} rows, expected {len(wanted)}")
    rows = [{"a": "seg_sky", "b": column, "n": len(table), "pearson_r": table["seg_sky"].corr(table[column])}
            for column in ("seg_road", "seg_vegetation", "seg_building", "Average")]
    out = ROOT / "docs" / "results" / "check_sky_road_vegetation.csv"
    pd.DataFrame(rows).round(6).to_csv(out, index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
