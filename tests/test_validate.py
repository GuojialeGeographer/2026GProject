"""Validation tests: agreement between predicted scores and a reference."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pyrestore.validate import validate_continuous


def test_validate_continuous_perfect_and_missing_pairs():
    pred = pd.DataFrame(
        {"capture_id": [f"c{i}" for i in range(5)], "vlm_x": [0.1, 0.3, 0.5, 0.7, 0.9]}
    )
    reference = pd.DataFrame(
        {"capture_id": [f"c{i}" for i in range(5)], "x": [0.1, 0.3, 0.5, 0.7, 0.9], "y": [1, 2, 3, 4, 5]}
    )
    report = validate_continuous(pred, reference, {"vlm_x": "x", "vlm_missing": "y"})
    assert report.loc[0, "pearson_r"] == 1.0
    assert report.loc[0, "pearson_p"] == pytest.approx(0.0)
    assert report.loc[0, "pearson_ci_low"] == pytest.approx(1.0)
    assert report.loc[0, "pearson_ci_high"] == pytest.approx(1.0)
    assert report.loc[0, "spearman_p"] == pytest.approx(0.0)
    assert report.loc[0, "n"] == 5
    # Missing predicted column reported, not raised.
    missing = report[report["target"] == "vlm_missing"].iloc[0]
    assert np.isnan(missing["pearson_r"]) and missing["n"] == 0
    assert missing["status"] == "missing_column"


def test_continuous_zero_overlap_is_not_validated():
    pred = pd.DataFrame({"capture_id": ["p"], "vlm_x": [0.5]})
    reference = pd.DataFrame({"capture_id": ["r"], "x": [0.5]})
    report = validate_continuous(pred, reference, {"vlm_x": "x"})
    assert report.iloc[0]["status"] == "no_overlap"
    assert report.iloc[0]["n_overlap"] == 0


def test_validate_continuous_reports_calibration_columns():
    pred = pd.DataFrame({"capture_id": ["a", "b", "c", "d"], "vlm_x": [0.6, 0.7, 0.7, 0.9]})
    reference = pd.DataFrame({"capture_id": ["a", "b", "c", "d"], "x": [0.2, 0.4, 0.5, 0.7]})
    row = validate_continuous(pred, reference, {"vlm_x": "x"}).iloc[0]
    assert row["predicted_mean"] == pytest.approx(0.725)
    assert row["reference_mean"] == pytest.approx(0.45)
    assert row["predicted_sd"] == pytest.approx(pd.Series([0.6, 0.7, 0.7, 0.9]).std(), abs=1e-4)
    assert row["predicted_min"] == pytest.approx(0.6) and row["predicted_max"] == pytest.approx(0.9)
    assert row["reference_min"] == pytest.approx(0.2) and row["reference_max"] == pytest.approx(0.7)
    assert row["predicted_unique_values"] == 3
    assert row["mae"] == pytest.approx(0.275)
    # Positive bias: the model scores above the human reference on average.
    assert row["mean_bias"] == pytest.approx(0.275)


def test_validate_continuous_calibration_is_empty_for_missing_column():
    pred = pd.DataFrame({"capture_id": ["a"], "vlm_x": [0.5]})
    reference = pd.DataFrame({"capture_id": ["a"], "x": [0.5]})
    row = validate_continuous(pred, reference, {"vlm_missing": "x"}).iloc[0]
    assert row["predicted_unique_values"] == 0
    assert np.isnan(row["mae"]) and np.isnan(row["mean_bias"])
