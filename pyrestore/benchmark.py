"""Spatial-block model comparison on a PyRestore indicator table.

Question answered: how well do CV features, VLM scores, or both predict a human rating when the
model is always tested on a part of the city it has not seen?

The captures are split into contiguous longitude blocks. Each block is predicted by a model fitted
on the other blocks; any hyper-parameter is chosen inside the training blocks only (inner
leave-one-block-out).

An optional extra feature is the rating of similar places (``PRIOR_COLUMN``): for an image, the
mean human rating of the k images that look most alike among images that already have a rating.
The look-alikes are always taken from other blocks than the image itself, so an image never meets
its own rating or the rating of a neighbour in the same part of the city.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

RIDGE_ALPHAS = np.logspace(-3, 3, 13)
FOREST_GRID = {"min_samples_leaf": [1, 5, 15], "max_features": [1.0, 0.5]}
PRIOR_COLUMN = "prior_rating"
PRIOR_K = (2, 5, 10, 20, 40)


def longitude_blocks(lon: pd.Series, n_blocks: int = 5) -> np.ndarray:
    """Equal-count longitude blocks, numbered 0 (west) to n_blocks - 1 (east)."""
    return pd.qcut(lon, n_blocks, labels=False).to_numpy()


def _fit_predict(model: str, x_train, y_train, groups_train, x_test, seed: int, n_jobs: int):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if model == "mean":
        return np.full(len(x_test), float(np.mean(y_train))), {}
    inner = LeaveOneGroupOut()
    if model == "ridge":
        search = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": list(RIDGE_ALPHAS)},
            cv=inner,
            scoring="neg_mean_squared_error",
        )
    elif model == "forest":
        search = GridSearchCV(
            RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=n_jobs),
            FOREST_GRID,
            cv=inner,
            scoring="neg_mean_squared_error",
        )
    else:
        raise ValueError(f"unknown model {model!r}; use 'mean', 'ridge' or 'forest'")
    search.fit(x_train, y_train, groups=groups_train)
    return search.predict(x_test), dict(search.best_params_)


def cosine_similarity(vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity between all rows of a table of image vectors."""
    unit = np.asarray(vectors, dtype=float)
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    return unit @ unit.T


def similar_place_rating(
    similarity: np.ndarray, ratings: np.ndarray, blocks: np.ndarray, query: np.ndarray, pool: np.ndarray, k: int
) -> np.ndarray:
    """Mean rating of the k images of ``pool`` most similar to each image of ``query``.

    ``similarity`` is the square similarity matrix of all images; ``query`` and ``pool`` are row
    numbers. Images of the query's own block are left out of the pool, which also leaves out the
    query itself. Raises ``ValueError`` when fewer than k images remain.
    """
    out = np.empty(len(query))
    for n, i in enumerate(query):
        candidates = pool[blocks[pool] != blocks[i]]
        if len(candidates) < k:
            raise ValueError(f"only {len(candidates)} rated images outside block {blocks[i]}, need {k}")
        nearest = candidates[np.argsort(-similarity[i, candidates], kind="stable")[:k]]
        out[n] = ratings[nearest].mean()
    return out


def most_similar(
    similarity: np.ndarray, blocks: np.ndarray, image: int, k: int, exclude_blocks: Sequence[int] = ()
) -> np.ndarray:
    """Row numbers of the k images most similar to ``image``, most similar first.

    The block of the image itself is always left out, which also leaves out the image; the blocks
    in ``exclude_blocks`` are left out as well. Used to choose the similar places whose ratings
    are written into a prompt: with the held-out block in ``exclude_blocks``, the prompt of a
    training image holds no rating from the block that is being predicted.
    """
    banned = {int(blocks[image]), *(int(b) for b in exclude_blocks)}
    candidates = np.flatnonzero(~np.isin(blocks, list(banned)))
    if len(candidates) < k:
        raise ValueError(f"only {len(candidates)} images outside blocks {sorted(banned)}, need {k}")
    return candidates[np.argsort(-similarity[image, candidates], kind="stable")[:k]]


def near_block_boundary(lon: pd.Series, lat: pd.Series, blocks: np.ndarray, km: float = 1.0) -> np.ndarray:
    """True for points closer than ``km`` (east-west) to a boundary between two longitude blocks."""
    lon_values, near = lon.to_numpy(dtype=float), np.zeros(len(lon), dtype=bool)
    km_per_degree = 111.32 * np.cos(np.radians(float(lat.mean())))
    for block in np.unique(blocks)[:-1]:
        boundary = (lon_values[blocks == block].max() + lon_values[blocks == block + 1].min()) / 2
        near |= np.abs(lon_values - boundary) * km_per_degree < km
    return near


def _candidates(model: str, seed: int, n_jobs: int) -> list[tuple[dict[str, Any], Any]]:
    """The settings tried for a model, each with a fresh estimator."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if model == "ridge":
        return [({"ridge__alpha": float(a)}, make_pipeline(StandardScaler(), Ridge(alpha=a))) for a in RIDGE_ALPHAS]
    if model == "forest":
        return [({"max_features": f, "min_samples_leaf": leaf},
                 RandomForestRegressor(n_estimators=300, max_features=f, min_samples_leaf=leaf, random_state=seed,
                                       n_jobs=n_jobs))
                for f in FOREST_GRID["max_features"] for leaf in FOREST_GRID["min_samples_leaf"]]
    raise ValueError(f"unknown model {model!r}; use 'ridge' or 'forest'")


def _fit_predict_with_prior(
    model: str, x: np.ndarray, y: np.ndarray, blocks: np.ndarray, train: np.ndarray, test: np.ndarray,
    similarity: np.ndarray, k_values: Sequence[int], seed: int, n_jobs: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit on the rows ``train`` and predict the rows ``test`` with the rating of similar places added.

    Nothing of the test block is used. k is the value whose out-of-block prior is closest to the
    ratings inside the training blocks. The model settings are chosen by leaving one training block
    out at a time; in each of these rounds the prior is rebuilt from the remaining blocks only.
    """
    def features(rows: np.ndarray, pool: np.ndarray, k: int) -> np.ndarray:
        return np.column_stack([x[rows], similar_place_rating(similarity, y, blocks, rows, pool, k)])

    errors = [float(np.mean((similar_place_rating(similarity, y, blocks, train, train, k) - y[train]) ** 2))
              for k in k_values]
    k = int(k_values[int(np.argmin(errors))])
    candidates = _candidates(model, seed, n_jobs)
    inner_error = np.zeros(len(candidates))
    inner_blocks = np.unique(blocks[train])
    for held in inner_blocks:
        fit_rows, check_rows = train[blocks[train] != held], train[blocks[train] == held]
        x_fit, x_check = features(fit_rows, fit_rows, k), features(check_rows, fit_rows, k)
        for n, (_, estimator) in enumerate(candidates):
            estimator.fit(x_fit, y[fit_rows])
            inner_error[n] += float(np.mean((estimator.predict(x_check) - y[check_rows]) ** 2)) / len(inner_blocks)
    params, estimator = candidates[int(np.argmin(inner_error))]
    estimator.fit(features(train, train, k), y[train])
    return estimator.predict(features(test, train, k)), {"prior_k": k, **params}


def block_predictions(
    table: pd.DataFrame,
    target: str,
    features: Sequence[str],
    blocks: np.ndarray,
    model: str,
    *,
    seed: int = 42,
    n_jobs: int = 1,
    similarity: np.ndarray | None = None,
    prior_k: Sequence[int] = PRIOR_K,
    train_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Out-of-block predictions for every row, plus the settings chosen for each held-out block.

    If ``features`` contains ``PRIOR_COLUMN``, the rating of similar places is computed inside
    every fold from ``similarity`` (see ``cosine_similarity``); the column need not exist in the
    table. ``train_mask`` marks the rows that may be used for fitting and as similar places; all
    rows are still predicted.

    A feature name may contain ``{block}``. It is replaced by the number of the held-out block, so
    a feature that was built once for every held-out block (for example a VLM score whose prompt
    must not contain ratings of that block) is read from the column that belongs to the fold.
    """
    y = table[target].to_numpy(dtype=float)
    with_prior = PRIOR_COLUMN in features
    if with_prior and similarity is None:
        raise ValueError(f"{PRIOR_COLUMN!r} needs the similarity matrix of the images")
    names = [name for name in features if name != PRIOR_COLUMN]
    usable = np.ones(len(table), dtype=bool) if train_mask is None else np.asarray(train_mask, dtype=bool)
    predicted = np.full(len(table), np.nan)
    chosen: list[dict[str, Any]] = []
    for block in np.unique(blocks):
        columns = [name.replace("{block}", str(int(block))) for name in names]
        x = table[columns].to_numpy(dtype=float) if columns else np.zeros((len(table), 0))
        test = blocks == block
        fit = ~test & usable
        if with_prior:
            prediction, params = _fit_predict_with_prior(
                model, x, y, blocks, np.flatnonzero(fit), np.flatnonzero(test), similarity, prior_k, seed, n_jobs
            )
        else:
            prediction, params = _fit_predict(model, x[fit], y[fit], blocks[fit], x[test], seed, n_jobs)
        predicted[test] = prediction
        chosen.append({"held_out_block": int(block), **params})
    return predicted, chosen


def score(y: np.ndarray, predicted: np.ndarray, blocks: np.ndarray) -> dict[str, float]:
    """Pooled out-of-block R2, RMSE and Pearson r, and the same R2 / RMSE inside each block.

    Pooled R2 compares all held-out predictions with the overall mean of the target. Block R2
    compares them with that block's own mean, so it is lower when blocks differ in level.
    """
    from sklearn.metrics import mean_squared_error, r2_score

    out = {
        "r2": float(r2_score(y, predicted)),
        "rmse": float(mean_squared_error(y, predicted) ** 0.5),
        "pearson_r": float(np.corrcoef(y, predicted)[0, 1]) if np.std(predicted) > 0 else float("nan"),
    }
    for block in np.unique(blocks):
        inside = blocks == block
        out[f"r2_block{int(block) + 1}"] = float(r2_score(y[inside], predicted[inside]))
        out[f"rmse_block{int(block) + 1}"] = float(mean_squared_error(y[inside], predicted[inside]) ** 0.5)
    return out


def compare(
    table: pd.DataFrame,
    target: str,
    feature_sets: Mapping[str, Sequence[str]],
    blocks: np.ndarray,
    *,
    models: Sequence[str] = ("ridge", "forest"),
    seeds: Sequence[int] = (42,),
    n_jobs: int = 1,
    similarity: np.ndarray | None = None,
    train_mask: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str, int], np.ndarray]]:
    """Run every feature set with every model; return scores, chosen settings and predictions.

    The first row is a baseline that predicts the mean of the training blocks. Ridge does not use
    the seed, so it is run once; the forest is run once per seed.
    """
    y = table[target].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    settings: list[dict[str, Any]] = []
    predictions: dict[tuple[str, str, int], np.ndarray] = {}

    baseline, _ = block_predictions(table, target, [], blocks, "mean", train_mask=train_mask)
    predictions[("none", "mean", -1)] = baseline
    rows.append({"feature_set": "none", "model": "mean", "n_features": 0, "seed": -1, **score(y, baseline, blocks)})

    for name, columns in feature_sets.items():
        for model in models:
            for seed in seeds if model == "forest" else (-1,):
                predicted, chosen = block_predictions(
                    table, target, columns, blocks, model, seed=max(seed, 0), n_jobs=n_jobs,
                    similarity=similarity, train_mask=train_mask,
                )
                predictions[(name, model, seed)] = predicted
                rows.append(
                    {"feature_set": name, "model": model, "n_features": len(columns), "seed": seed,
                     **score(y, predicted, blocks)}
                )
                settings += [{"feature_set": name, "model": model, "seed": seed, **item} for item in chosen]
    return pd.DataFrame(rows), pd.DataFrame(settings), predictions


def spatial_cells(lon: pd.Series, lat: pd.Series, cell_deg: float = 0.05) -> pd.Series:
    """Label every point with the square cell of ``cell_deg`` degrees it falls in (about 5 km)."""
    return (np.floor(lon / cell_deg).astype(int).astype(str) + "_" + np.floor(lat / cell_deg).astype(int).astype(str))


def cell_bootstrap(cells: pd.Series, statistic: Any, *, n_boot: int = 2000, seed: int = 20261222) -> np.ndarray:
    """Recompute a statistic on resamples of whole spatial cells.

    Neighbouring images are not independent, so cells are drawn with replacement instead of single
    images. ``statistic`` receives an array of row positions and returns a number. The 2.5th and
    97.5th percentiles of the returned values give a 95% interval.
    """
    rng = np.random.default_rng(seed)
    positions = pd.Series(np.arange(len(cells)), index=cells.to_numpy())
    groups = [group.to_numpy() for _, group in positions.groupby(level=0)]
    values = np.empty(n_boot)
    for b in range(n_boot):
        picked = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        values[b] = statistic(picked)
    return values

