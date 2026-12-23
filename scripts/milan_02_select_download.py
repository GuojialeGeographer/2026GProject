"""Milan demo, step 2: choose the photos by rule, download them, and prepare the inputs.

    uv run python scripts/milan_02_select_download.py

Rules (nothing is picked by hand):
1. Season: one sequence from one month is used if, after thinning, it gives 50-100 photos with both
   park-edge and street photos. Sequence 7461 (June 2016) is the only one that does. The counts for
   every alternative are written to selection_options.csv.
2. Quality: every candidate photo is downloaded first; photos whose sharpness (variance of the
   Laplacian at 640 px width) is below 25% of the sequence median are dropped as blurred.
3. Bonnet: averaged over all photos, the bottom rows that stay dark (mean brightness below 70 of
   255) are the car's bonnet. Their height plus a 1% margin is cut off every photo; the measured
   fraction is written to selection_log.json.
4. Spacing: photos are taken in driving order and kept only if at least 50 m from every photo
   already kept.

Rules 2 and 4 are functions of pyrestore.manifest, which the upload page uses as well.

Writes data/milan/images/ (JPEGs with the bonnet cut off), manifest.csv, attribution.csv,
selection_options.csv, selection_candidates.csv (every candidate with its sharpness and what the
rules decided) and selection_log.json. The 271 downloaded candidates are kept in
outputs/milan_work/. Runtime: about 2 minutes (271 downloads).
"""
from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
from shapely.geometry import Point, Polygon

from pyrestore.manifest import BLUR_FRACTION_OF_MEDIAN, SPACING_M, blur_threshold, sharpness, spaced

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "milan"
WORK = ROOT / "outputs" / "milan_work"
FULL, CROPPED = WORK / "images_uncropped", OUT / "images"
for folder in (FULL, CROPPED):
    folder.mkdir(parents=True, exist_ok=True)

RADIUS_M, PARK_EDGE_M = 800.0, 60.0
CHOSEN_SEQUENCE = 7461
UNAVAILABLE = {51043: "image URLs return HTTP 500"}
GROUPS = {
    "2016-06 (sequence 7461)": [7461],
    "2018-10 (sequence 1302669)": [1302669],
    "2019-01 (sequences 1353725 + 1324269)": [1353725, 1324269],
    "2017-02 (sequence 51043, images unavailable)": [51043],
    "leaf-on months 2016-06 + 2018-10": [7461, 1302669],
    "all four usable sequences": [7461, 1302669, 1353725, 1324269],
}
LICENCE = "CC BY-SA 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"


def add_geometry(table: pd.DataFrame) -> pd.DataFrame:
    park = json.loads((OUT / "park_outline_osm.json").read_text())["elements"][0]["geometry"]
    to_utm = Transformer.from_crs(4326, 32632, always_xy=True)
    polygon = Polygon([to_utm.transform(p["lon"], p["lat"]) for p in park])
    table = table.copy()
    table["x"], table["y"] = to_utm.transform(table["lon"].to_numpy(), table["lat"].to_numpy())
    table["park_distance_m"] = [0.0 if polygon.contains(Point(x, y)) else polygon.exterior.distance(Point(x, y))
                                for x, y in zip(table["x"], table["y"], strict=True)]
    table["setting"] = np.where(table["park_distance_m"] <= PARK_EDGE_M, "park edge", "street")
    return table


def thin(table: pd.DataFrame, order: list[int]) -> pd.DataFrame:
    """The photos in driving order, each kept only if at least SPACING_M from every photo already kept."""
    table = table.assign(thin_order=table["sequenceId"].map({s: i for i, s in enumerate(order)}))
    table = table.sort_values(["thin_order", "sequenceIndex"]).drop(columns="thin_order")
    return table[spaced(table["x"], table["y"], SPACING_M)]


def options_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, sequences in GROUPS.items():
        for radius in (400, 600, 800):
            subset = table[table["sequenceId"].isin(sequences) & (table["distance_to_centre_m"] <= radius)]
            kept = thin(subset, sequences)
            rows.append({"season_group": name, "radius_m": radius, "photos_available": len(subset),
                         "after_50m_thinning": len(kept),
                         "park_edge": int((kept["setting"] == "park edge").sum()) if len(kept) else 0,
                         "street": int((kept["setting"] == "street").sum()) if len(kept) else 0})
    return pd.DataFrame(rows)


def download(row) -> tuple[int, str]:
    target = FULL / f"kv_{row.id}.jpg"
    if target.exists() and target.stat().st_size > 10_000:
        return row.id, "cached"
    for attempt in range(3):
        try:
            request = urllib.request.Request(row.imageLthUrl, headers={"User-Agent": "pyrestore-milan-demo/0.1"})
            target.write_bytes(urllib.request.urlopen(request, timeout=90).read())
            Image.open(target).verify()
            return row.id, "ok"
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            time.sleep(1 + attempt)
    target.unlink(missing_ok=True)
    return row.id, f"failed: {error}"


def bonnet_fraction(paths: list[Path]) -> tuple[float, list[float]]:
    """Height of the dark band at the bottom of the frame (the car's bonnet), as a fraction.

    Averaged over all photos, street rows are mid-grey; the bonnet rows are dark. Rows are counted
    from the bottom for as long as their average brightness stays below 70 (of 255).
    """
    stack = np.stack([cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (320, 240), interpolation=cv2.INTER_AREA)
                      for p in paths]).astype(np.float32)
    row_brightness = stack.mean(axis=(0, 2))
    rows = 0
    for value in row_brightness[::-1]:
        if value >= 70.0:
            break
        rows += 1
    return rows / 240.0, [round(float(v), 1) for v in row_brightness[-24:]]


def main() -> None:
    photos = add_geometry(pd.read_csv(WORK / "kartaview_photos_800m.csv"))
    options = options_table(photos)
    options.to_csv(OUT / "selection_options.csv", index=False)

    candidates = photos[(photos["sequenceId"] == CHOSEN_SEQUENCE) & (photos["distance_to_centre_m"] <= RADIUS_M)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        status = dict(pool.map(download, candidates.itertuples()))
    failed = {k: v for k, v in status.items() if v.startswith("failed")}
    candidates = candidates[~candidates["id"].isin(failed)].copy()

    candidates["sharpness"] = [sharpness(FULL / f"kv_{i}.jpg") for i in candidates["id"]]
    threshold = blur_threshold(candidates["sharpness"])
    blurred = candidates[candidates["sharpness"] < threshold]
    sharp = candidates[candidates["sharpness"] >= threshold]

    crop_fraction, bottom_profile = bonnet_fraction([FULL / f"kv_{i}.jpg" for i in sharp["id"]])
    crop_fraction = round(min(crop_fraction + 0.01, 0.35), 3) if crop_fraction > 0 else 0.0
    selected = thin(sharp, [CHOSEN_SEQUENCE]).reset_index(drop=True)
    decision = np.where(candidates["sharpness"] < threshold, "blurred",
                        np.where(candidates["id"].isin(selected["id"]), "kept", "closer than 50 m to a kept photo"))
    (candidates.assign(sharpness=candidates["sharpness"].round(1), decision=decision)
     .rename(columns={"id": "photo_id", "sequenceIndex": "sequence_index"})
     .sort_values("sequence_index")[["photo_id", "sequence_index", "lon", "lat", "sharpness", "decision"]]
     .to_csv(OUT / "selection_candidates.csv", index=False))

    for photo_id in selected["id"]:
        image = Image.open(FULL / f"kv_{photo_id}.jpg").convert("RGB")
        width, height = image.size
        image.crop((0, 0, width, int(round(height * (1 - crop_fraction))))).save(CROPPED / f"kv_{photo_id}.jpg", quality=92)
    for extra in set(p.name for p in CROPPED.glob("kv_*.jpg")) - {f"kv_{i}.jpg" for i in selected["id"]}:
        (CROPPED / extra).unlink()

    selected["capture_id"] = "kv-" + selected["id"].astype(str)
    selected["site_id"] = selected["capture_id"]
    selected["source_url"] = ("https://kartaview.org/details/" + selected["sequenceId"].astype(str) + "/"
                              + selected["sequenceIndex"].astype(str))
    selected["captured_at"] = selected["shotDate"].str[:19]
    selected["source"] = "KartaView sequence " + selected["sequenceId"].astype(str)
    selected["licence"] = LICENCE

    manifest = selected.assign(image_path="images/" + "kv_" + selected["id"].astype(str) + ".jpg")[
        ["site_id", "capture_id", "image_path", "lon", "lat", "captured_at", "heading", "source", "licence"]]
    manifest.to_csv(OUT / "manifest.csv", index=False)
    uncropped = manifest.assign(image_path="images_uncropped/" + "kv_" + selected["id"].astype(str) + ".jpg")
    uncropped.to_csv(WORK / "manifest_uncropped.csv", index=False)

    attribution = selected.rename(columns={"id": "photo_id", "sequenceId": "sequence_id", "sequenceIndex": "sequence_index"})[
        ["capture_id", "photo_id", "sequence_id", "sequence_index", "captured_at", "lat", "lon", "heading", "setting",
         "park_distance_m", "source_url"]].copy()
    attribution["park_distance_m"] = attribution["park_distance_m"].round(1)
    attribution["credit"] = "© KartaView contributors"
    attribution["licence"] = LICENCE
    attribution["licence_url"] = LICENCE_URL
    attribution["changes"] = f"resized by KartaView to 1280 px; bottom {crop_fraction:.1%} of the frame (car bonnet) cut off"
    attribution.to_csv(OUT / "attribution.csv", index=False)

    log = {
        "centre_lat_lon": [45.4746, 9.2050], "radius_m": RADIUS_M, "spacing_m": SPACING_M,
        "chosen_sequence": CHOSEN_SEQUENCE, "month": "2016-06",
        "sequences_not_used": {"51043": UNAVAILABLE[51043], "1302669": "other season (2018-10)",
                               "1324269": "other season (2019-01); dirty windscreen and reflections in the samples viewed",
                               "1353725": "other season (2019-01)"},
        "candidates_within_radius": int(len(status)), "download_failed": len(failed),
        "blur_rule": f"sharpness < {BLUR_FRACTION_OF_MEDIAN} x sequence median", "blur_threshold": round(threshold, 1),
        "sharpness_median": round(float(candidates["sharpness"].median()), 1), "dropped_as_blurred": int(len(blurred)),
        "blurred_photo_ids": [int(i) for i in blurred["id"]],
        "bonnet_crop_fraction_from_bottom": crop_fraction, "mean_brightness_of_bottom_24_rows_of_240": bottom_profile,
        "after_quality_filter": int(len(sharp)), "after_50m_thinning": int(len(selected)),
        "park_edge": int((selected["setting"] == "park edge").sum()), "street": int((selected["setting"] == "street").sum()),
        "image_size_px": sorted({Image.open(FULL / f"kv_{i}.jpg").size for i in selected["id"]}),
    }
    (OUT / "selection_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print(options.to_string(index=False))
    print(json.dumps({k: v for k, v in log.items() if k != "mean_brightness_of_bottom_24_rows_of_240"}, indent=1, ensure_ascii=False))
    print("mean brightness, bottom 24 of 240 rows (top to bottom):", bottom_profile)


if __name__ == "__main__":
    main()
