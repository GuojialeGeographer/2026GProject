"""Tables of the example photo that steps 01 to 04 of Figure 2 follow through the tool.

    uv run python scripts/make_example_data.py

Runs SegFormer and the VLM on the one open-licence photo in data/example/ and stores the visual indicators,
the four scores and the class of every pixel there. scripts/make_framework_figure.py draws Figure 2 from
these files. Needs the cv extra and OPENAI_API_KEY in .env; one request is sent. The stored files were
made this way, so the script only has to be run again when the model or the prompt changes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image

from pyrestore import load_config, run_task

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "data" / "example"
IMAGE = EX / "commons_citta_studi_1920.jpg"
CAPTURE_ID = "commons-citta-studi-2018"
LON, LAT = 9.225, 45.47777778  # as declared on the Wikimedia Commons file page


def main() -> None:
    """Run SegFormer and one VLM request on the photo; store everything the figure needs."""
    from dotenv import load_dotenv

    from pyrestore.cv import segment_map

    load_dotenv(ROOT / ".env")
    pd.DataFrame([{"site_id": "milan-piazza-leonardo", "capture_id": CAPTURE_ID, "image_path": IMAGE.name,
                   "lon": LON, "lat": LAT, "source": "Wikimedia Commons, File:Città Studi.jpg, by Jwslubbock",
                   "licence": "CC BY-SA 3.0"}]).to_csv(EX / "manifest.csv", index=False)
    cfg = load_config(str(ROOT / "config" / "milan.yaml"), overrides={
        "vlm": {"offline": False, "allow_remote_images": True, "cache_db": str(ROOT / "cache" / "example_vlm.sqlite")}})
    result = run_task(EX / "manifest.csv", ROOT / "tasks" / "prs11.yaml", cfg, out_dir=ROOT / "outputs" / "example",
                      make_map=False)
    assert result["vlm_scores"]["vlm_status"].eq("ok").all(), result["vlm_scores"]["vlm_error"].tolist()
    result["cv_features"].to_csv(EX / "cv_features.csv", index=False)
    result["vlm_scores"].to_csv(EX / "vlm_scores.csv", index=False)

    classes, id2label = segment_map(str(IMAGE), cfg["cv"]["segmenter"])
    for class_id, name in id2label.items():  # the stored class map must match the stored shares
        assert abs(float((classes == class_id).mean()) - float(result["cv_features"].iloc[0][f"seg_{name}"])) < 1e-9
    Image.fromarray(classes, mode="L").save(EX / "segmentation_classes.png")
    (EX / "segmentation_id2label.json").write_text(json.dumps(id2label, indent=1))


if __name__ == "__main__":
    main()
