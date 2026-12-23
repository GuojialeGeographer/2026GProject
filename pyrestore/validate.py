"""Compare predicted scores with a reference such as human ratings.

When no reference is given the pipeline writes ``not_validated`` instead of a number. The type of
the reference is carried into the report so that it is clear what the scores were compared with.
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import pearsonr, spearmanr


def validate_continuous(
    pred: pd.DataFrame,
    reference: pd.DataFrame,
    mapping: dict[str, str],
    *,
    id_col: str = "capture_id",
    reference_type: str = "unspecified_reference",
) -> pd.DataFrame:
    """Compare predicted scores against reference values for declared column pairs.

    ``mapping`` is ``{predicted_column: reference_column}``. Returns one tidy row per pair with
    Pearson r (p-value and 95% CI), Spearman rho and n. Because correlation does not test
    calibration, each row also carries the predicted and reference mean, standard deviation and
    range, the number of distinct predicted values, the mean absolute error and the mean bias
    (predicted minus reference). Column pairs missing from either table are reported with NaN
    metrics and n=0 instead of raising, so partially available references stay usable.
    """
    if id_col not in pred.columns or id_col not in reference.columns:
        raise KeyError(f"Both prediction and reference tables must contain {id_col!r}")
    if pred[id_col].duplicated().any() or reference[id_col].duplicated().any():
        raise ValueError(f"Prediction/reference tables must have unique {id_col!r} values")

    reference_columns = {column: f"__reference__{column}" for column in reference.columns if column != id_col}
    reference_renamed = reference.rename(columns=reference_columns)
    merged = pred.merge(reference_renamed, on=id_col, how="inner", validate="one_to_one")
    rows = []
    for pred_col, ref_col in mapping.items():
        ref_merged_col = reference_columns.get(ref_col)
        if pred_col not in pred.columns or ref_col not in reference.columns:
            rows.append(
                {
                    "kind": "continuous",
                    "target": pred_col,
                    "reference_column": ref_col,
                    "reference_type": reference_type,
                    "pearson_r": float("nan"),
                    "pearson_p": float("nan"),
                    "pearson_ci_low": float("nan"),
                    "pearson_ci_high": float("nan"),
                    "spearman_rho": float("nan"),
                    "spearman_p": float("nan"),
                    "n": 0,
                    "n_overlap": int(len(merged)),
                    **_calibration(None, None),
                    "status": "missing_column",
                }
            )
            continue
        p = pd.to_numeric(merged[pred_col], errors="coerce")
        r = pd.to_numeric(merged[ref_merged_col], errors="coerce")
        valid = p.notna() & r.notna()
        n = int(valid.sum())
        status = "validated"
        if n >= 2:
            if p[valid].nunique() < 2 or r[valid].nunique() < 2:
                pearson = spearman = float("nan")
                pearson_p = spearman_p = float("nan")
                pearson_ci_low = pearson_ci_high = float("nan")
                status = "constant_input"
            else:
                pearson_result = pearsonr(p[valid], r[valid])
                pearson = float(pearson_result.statistic)
                pearson_p = float(pearson_result.pvalue)
                pearson_ci = pearson_result.confidence_interval(confidence_level=0.95)
                pearson_ci_low = float(pearson_ci.low)
                pearson_ci_high = float(pearson_ci.high)
                spearman_result = spearmanr(p[valid], r[valid])
                spearman = float(spearman_result.statistic)
                spearman_p = float(spearman_result.pvalue)
        else:
            pearson = spearman = float("nan")
            pearson_p = spearman_p = float("nan")
            pearson_ci_low = pearson_ci_high = float("nan")
            status = "no_overlap" if len(merged) == 0 else "insufficient_sample"
        rows.append(
            {
                "kind": "continuous",
                "target": pred_col,
                "reference_column": ref_col,
                "reference_type": reference_type,
                "pearson_r": round(pearson, 4) if pearson == pearson else float("nan"),
                "pearson_p": pearson_p,
                "pearson_ci_low": (
                    round(pearson_ci_low, 4)
                    if pearson_ci_low == pearson_ci_low
                    else float("nan")
                ),
                "pearson_ci_high": (
                    round(pearson_ci_high, 4)
                    if pearson_ci_high == pearson_ci_high
                    else float("nan")
                ),
                "spearman_rho": round(spearman, 4) if spearman == spearman else float("nan"),
                "spearman_p": spearman_p,
                "n": n,
                "n_overlap": int(len(merged)),
                **_calibration(p[valid], r[valid]),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


_CALIBRATION_KEYS = (
    "predicted_mean",
    "reference_mean",
    "predicted_sd",
    "reference_sd",
    "predicted_min",
    "predicted_max",
    "reference_min",
    "reference_max",
    "predicted_unique_values",
    "mae",
    "mean_bias",
)


def _calibration(predicted: pd.Series | None, reference: pd.Series | None) -> dict[str, float]:
    """Scale-level agreement for one target: location, spread, range, resolution and error.

    ``mean_bias`` is predicted minus reference, so a positive value means the model scores
    higher than the human reference on average. Empty inputs give NaN (and 0 unique values).
    """
    if predicted is None or reference is None or len(predicted) == 0:
        values: dict[str, float] = dict.fromkeys(_CALIBRATION_KEYS, float("nan"))
        values["predicted_unique_values"] = 0
        return values
    predicted = predicted.astype(float)
    reference = reference.astype(float)
    difference = predicted - reference

    def _r(value: float) -> float:
        return round(float(value), 6) if value == value else float("nan")

    return {
        "predicted_mean": _r(predicted.mean()),
        "reference_mean": _r(reference.mean()),
        "predicted_sd": _r(predicted.std()),
        "reference_sd": _r(reference.std()),
        "predicted_min": _r(predicted.min()),
        "predicted_max": _r(predicted.max()),
        "reference_min": _r(reference.min()),
        "reference_max": _r(reference.max()),
        "predicted_unique_values": int(predicted.nunique()),
        "mae": _r(difference.abs().mean()),
        "mean_bias": _r(difference.mean()),
    }
