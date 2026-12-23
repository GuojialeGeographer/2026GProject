"""The rules for leaving out photos, and the photo selection of the Milan case that was made with them."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pyrestore.manifest import blur_threshold, spaced, utm_xy

MILAN = Path(__file__).resolve().parents[1] / "data" / "milan"


def test_spaced_keeps_a_photo_only_if_far_from_every_photo_already_kept():
    x = np.array([0.0, 30.0, 60.0, 80.0, 110.0])
    assert spaced(x, np.zeros(5), 50.0).tolist() == [True, False, True, False, True]
    assert spaced(x[::-1], np.zeros(5), 50.0).tolist() == [True, False, True, False, True]      # 110, 50, 0 are kept
    assert spaced([], [], 50.0).tolist() == []
    assert blur_threshold([100.0, 400.0, 800.0]) == 100.0


def test_milan_selection_is_reproduced_from_the_stored_candidates():
    """The 271 candidates with their sharpness give the 12 blurred photos of the log and the 59 of the manifest."""
    candidates = pd.read_csv(MILAN / "selection_candidates.csv").sort_values("sequence_index")
    log = json.loads((MILAN / "selection_log.json").read_text())
    assert len(candidates) == log["candidates_within_radius"]
    blurred = candidates["sharpness"] < blur_threshold(candidates["sharpness"])
    assert candidates.loc[blurred, "photo_id"].tolist() == log["blurred_photo_ids"]
    sharp = candidates[~blurred]
    kept = sharp[spaced(*utm_xy(sharp["lon"], sharp["lat"]), log["spacing_m"])]
    manifest = pd.read_csv(MILAN / "manifest.csv")
    assert ("kv-" + kept["photo_id"].astype(str)).tolist() == manifest["capture_id"].tolist()
    assert (candidates["decision"] == "kept").sum() == len(manifest) == log["after_50m_thinning"]
