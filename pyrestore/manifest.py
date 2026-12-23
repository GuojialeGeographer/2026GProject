"""Image manifest: one row per street-view image.

Required columns are ``site_id, capture_id, image_path, lon, lat``; optional columns are
``captured_at, heading, camera, source, licence``. A four-column file (``image, image_path, lon,
lat``) is also accepted, with ``image`` used as both site and capture id.

Optional columns are never guessed from pixels or file names: when absent they are added empty
and stay empty.

The last part holds the rules for choosing the photos that enter a manifest: blurred photos and photos
taken close together are left out. The photos of the Milan case were chosen with these rules
(scripts/milan_02_select_download.py), and the upload page proposes the same check for the photos of
a user (upload_app.py).
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["site_id", "capture_id", "image_path", "lon", "lat"]
FOUR_COLUMN_ID_COLUMNS = ["image", "image_path", "lon", "lat"]
OPTIONAL_COLUMNS = ["captured_at", "heading", "camera", "source", "licence"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _adapt_four_column(table: pd.DataFrame) -> pd.DataFrame:
    """Map a four-column manifest (image, image_path, lon, lat) onto the current contract."""
    if "site_id" in table.columns:
        return table
    missing = [column for column in FOUR_COLUMN_ID_COLUMNS if column not in table.columns]
    if missing:
        return table  # let load_manifest report the missing required columns in full
    table = table.copy()
    table["site_id"] = table["image"].astype(str)
    if "capture_id" not in table.columns:
        table["capture_id"] = table["site_id"]
    return table


def load_manifest(
    manifest: str | os.PathLike[str] | pd.DataFrame,
    *,
    check_files: bool = True,
) -> pd.DataFrame:
    """Load and validate an image manifest; return one row per capture.

    Relative image paths are resolved against the manifest CSV's parent directory (or the working
    directory for in-memory frames). Raises ``ValueError`` on contract violations and
    ``FileNotFoundError`` when ``check_files`` is set and referenced images are missing.
    """
    if isinstance(manifest, pd.DataFrame):
        table = manifest.copy()
        base_dir = Path.cwd()
    else:
        manifest_path = Path(manifest).expanduser().resolve()
        if not manifest_path.exists():
            raise FileNotFoundError(f"Image manifest not found: {manifest_path}")
        table = pd.read_csv(manifest_path)
        base_dir = manifest_path.parent

    table = _adapt_four_column(table)
    missing = [column for column in REQUIRED_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(
            f"Image manifest is missing required columns: {missing}. "
            "A four-column manifest with an 'image' column is adapted automatically."
        )
    if table.empty:
        raise ValueError("Image manifest is empty.")

    for column in ("site_id", "capture_id"):
        if table[column].isna().any():
            raise ValueError(f"Image manifest contains missing {column} values.")
        table[column] = table[column].astype(str).str.strip()
        if table[column].eq("").any():
            raise ValueError(f"Image manifest contains empty {column} values.")
    if table["capture_id"].duplicated().any():
        duplicates = table.loc[table["capture_id"].duplicated(), "capture_id"].tolist()[:5]
        raise ValueError(f"Image manifest contains duplicate capture_id values: {duplicates}")

    for column in ("lon", "lat"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    if table[["lon", "lat"]].isna().any().any():
        raise ValueError("Image manifest contains missing or non-numeric coordinates.")
    if not table["lon"].between(-180, 180).all() or not table["lat"].between(-90, 90).all():
        raise ValueError("Image manifest contains coordinates outside valid longitude/latitude ranges.")

    for column in OPTIONAL_COLUMNS:
        if column not in table.columns:
            table[column] = pd.NA

    def _resolve_image_path(value: object) -> str:
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = base_dir / path
        return str(path.resolve())

    table["image_path"] = table["image_path"].map(_resolve_image_path)
    if check_files:
        missing_files = [p for p in table["image_path"] if not Path(p).is_file()]
        if missing_files:
            sample = missing_files[:3]
            raise FileNotFoundError(
                f"Manifest references {len(missing_files)} missing image(s): {sample}"
            )
    return table.reset_index(drop=True)


def parse_lonlat(image_id: str) -> tuple[float, float]:
    """Parse ``(lon, lat)`` from an id like ``201601_114.0055_22.6300.png``.

    Used for the Shenzhen file names; a manifest for another city should carry its coordinates
    in the ``lon`` and ``lat`` columns.
    """
    stem = os.path.basename(image_id)
    for ext in (".png", ".jpg", ".jpeg"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse lon/lat from image id {image_id!r}")
    try:
        lon, lat = float(parts[-2]), float(parts[-1])
    except ValueError as exc:
        raise ValueError(f"Cannot parse lon/lat from image id {image_id!r}") from exc
    return lon, lat


def manifest_from_directory(images_dir: str | os.PathLike[str]) -> pd.DataFrame:
    """Create a manifest for image files whose names encode ``..._<lon>_<lat>``.

    Arbitrary filenames require an explicit manifest CSV instead.
    """
    root = Path(images_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {root}")

    rows: list[dict[str, object]] = []
    invalid: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        try:
            lon, lat = parse_lonlat(path.name)
        except ValueError:
            invalid.append(path.name)
            continue
        rows.append(
            {
                "site_id": path.name,
                "capture_id": path.name,
                "image_path": str(path),
                "lon": lon,
                "lat": lat,
            }
        )

    if invalid:
        sample = invalid[:5]
        raise ValueError(
            f"Could not parse coordinates from {len(invalid)} filename(s), for example {sample}. "
            "Provide an explicit manifest CSV for arbitrary filenames."
        )
    if not rows:
        raise ValueError(f"No supported images found under {root}")
    return load_manifest(pd.DataFrame(rows), check_files=False)


def index_images_by_coord(
    images_dir: str, precision: int = 5
) -> dict[tuple[float, float], str]:
    """Index every image under ``images_dir`` by its (lon, lat) rounded to ``precision`` decimals."""
    index: dict[tuple[float, float], str] = {}
    for path in glob.glob(os.path.join(images_dir, "**", "*.png"), recursive=True):
        try:
            lon, lat = parse_lonlat(os.path.basename(path))
        except ValueError:
            continue
        index[(round(lon, precision), round(lat, precision))] = path
    return index


def resolve_image_path(
    image_id: str, coord_index: dict[tuple[float, float], str], precision: int = 5
) -> str | None:
    """Find the on-disk file for a labelled ``image_id`` via its rounded coordinates, or None."""
    try:
        lon, lat = parse_lonlat(image_id)
    except ValueError:
        return None
    return coord_index.get((round(lon, precision), round(lat, precision)))


# ------------------------------------------------------------------ choosing photos
BLUR_FRACTION_OF_MEDIAN = 0.25
SPACING_M = 50.0


def sharpness(path: Any) -> float:
    """Variance of the Laplacian of the grey picture at 640 px width. Needs OpenCV (the ``cv`` extra)."""
    import cv2

    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    grey = cv2.resize(grey, (640, int(grey.shape[0] * 640 / grey.shape[1])), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def blur_threshold(values: Any, fraction: float = BLUR_FRACTION_OF_MEDIAN) -> float:
    """A photo counts as blurred when its sharpness is below this value: a share of the median of its group."""
    return fraction * float(np.median(np.asarray(values, dtype=float)))


def utm_xy(lon: Any, lat: Any) -> tuple[np.ndarray, np.ndarray]:
    """Positions in metres: WGS 84 coordinates projected to the UTM zone of their mean longitude."""
    from pyproj import Transformer

    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    zone = int((lon.mean() + 180.0) // 6.0) + 1
    x, y = Transformer.from_crs(4326, (32600 if lat.mean() >= 0 else 32700) + zone, always_xy=True).transform(lon, lat)
    return np.asarray(x), np.asarray(y)


def spaced(x: Any, y: Any, spacing_m: float = SPACING_M) -> np.ndarray:
    """Take the photos in the given order and keep one only if it is at least ``spacing_m`` from every photo
    already kept. ``x`` and ``y`` are in metres. Returns True for the photos that are kept."""
    kept: list[tuple[float, float]] = []
    keep = []
    for px, py in zip(np.asarray(x, dtype=float), np.asarray(y, dtype=float), strict=True):
        far = all((px - kx) ** 2 + (py - ky) ** 2 >= spacing_m**2 for kx, ky in kept)
        keep.append(far)
        if far:
            kept.append((px, py))
    return np.array(keep, dtype=bool)
