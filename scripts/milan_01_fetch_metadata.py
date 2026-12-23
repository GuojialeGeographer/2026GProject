"""Milan demo, step 1: list every KartaView photo of five sequences near Porta Venezia.

    uv run python scripts/milan_01_fetch_metadata.py

KartaView's nearby query returns one photo per sequence, so each sequence is paged in full
(150 photos per page, no key needed) and then filtered by distance to the centre.
Writes outputs/milan_work/kartaview_photos_800m.csv. Runtime: about 1-2 minutes, about 65 requests.
"""
from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "milan_work"
RAW = OUT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
CENTRE_LAT, CENTRE_LON = 45.4746, 9.2050
SEQUENCES = [7461, 51043, 1302669, 1324269, 1353725]
API = "https://api.kartaview.org/2.0/photo/"
KEEP = ["id", "sequenceId", "sequenceIndex", "shotDate", "lat", "lng", "heading", "width", "height",
        "projection", "fieldOfView", "imageLthUrl", "imageProcUrl", "imageThUrl", "name", "qualityStatus"]


def metres(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371000.0 * math.asin(math.sqrt(a))


def fetch_sequence(sequence_id: int) -> list[dict]:
    cache = RAW / f"sequence_{sequence_id}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    photos, page = [], 1
    while True:
        query = urllib.parse.urlencode({"sequenceId": sequence_id, "itemsPerPage": 150, "page": page})
        request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "pyrestore-milan-demo/0.1"})
        result = json.load(urllib.request.urlopen(request, timeout=90)).get("result", {})
        data = result.get("data") or []
        photos += [{key: item.get(key) for key in KEEP} for item in data]
        if not data or not result.get("hasMoreData"):
            break
        page += 1
        time.sleep(0.2)
    cache.write_text(json.dumps(photos))
    return photos


def main() -> None:
    rows = []
    for sequence_id in SEQUENCES:
        photos = fetch_sequence(sequence_id)
        for photo in photos:
            lat, lon = float(photo["lat"]), float(photo["lng"])
            rows.append({**photo, "lat": lat, "lon": lon, "sequenceIndex": int(photo["sequenceIndex"]),
                         "distance_to_centre_m": metres(CENTRE_LAT, CENTRE_LON, lat, lon)})
        print(f"sequence {sequence_id}: {len(photos)} photos in total")
    table = pd.DataFrame(rows).drop(columns=["lng"])
    table["month"] = table["shotDate"].str[:7]
    near = table[table["distance_to_centre_m"] <= 800].sort_values(["sequenceId", "sequenceIndex"])
    near.to_csv(OUT / "kartaview_photos_800m.csv", index=False)
    summary = near.assign(within_400=near["distance_to_centre_m"] <= 400).groupby(["sequenceId", "month"]).agg(
        within_800=("id", "size"), within_400=("within_400", "sum"),
        width=("width", "first"), height=("height", "first"), projection=("projection", "first")).reset_index()
    summary.to_csv(ROOT / "data" / "milan" / "kartaview_sequences_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("total within 800 m:", len(near), "| within 400 m:", int((near["distance_to_centre_m"] <= 400).sum()))


if __name__ == "__main__":
    main()
