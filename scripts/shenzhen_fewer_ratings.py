"""Shenzhen: how many rated images does the rating of similar places need?

    OMP_NUM_THREADS=1 uv run python scripts/shenzhen_fewer_ratings.py

Table 11 fits every model on the 372 rated images of four blocks. Here only a random part of them
is kept: the same number from every block, so that the training images of a fold are spread over
the four other blocks. The images that are left out are used neither for fitting nor as similar
places; all 465 images are still predicted, each from the other blocks. The VLM scores and the VLM
scores with the rating of similar places use exactly the same images. Ridge regression only.
k is chosen as in Table 11, from the values of 2, 5, 10, 20 and 40 that the kept images allow.

Output: docs/results/check_fewer_rated_images.csv (median and 10th to 90th percentile of the
out-of-block R2 over the random draws). Runtime: about one minute.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from shenzhen_tables import FEATURE_SETS, TABLES, load, similarity_matrix
from sklearn.metrics import r2_score

from pyrestore.benchmark import PRIOR_K, block_predictions, longitude_blocks

PER_BLOCK = (10, 20, 30, 40, 60, 93)     # rated images kept in every block; 93 is all of them
DRAWS, SEED = 30, 20261222


def main() -> None:
    table = load()
    blocks = longitude_blocks(table["lon"], 5)
    similarity = similarity_matrix(table)
    y = table["Average"].to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []
    for per_block in PER_BLOCK:
        full = per_block == int((blocks == 0).sum())
        k_values = tuple(k for k in PRIOR_K if k <= 2 * per_block)     # the inner rounds search two blocks
        results = []
        for _ in range(1 if full else DRAWS):
            keep = np.zeros(len(table), dtype=bool)
            for block in np.unique(blocks):
                keep[rng.choice(np.flatnonzero(blocks == block), per_block, replace=False)] = True
            r2 = {}
            for name in ("VLM (4)", "VLM + prior (5)"):
                predicted, _ = block_predictions(table, "Average", FEATURE_SETS[name], blocks, "ridge",
                                                 similarity=similarity, prior_k=k_values, train_mask=keep)
                r2[name] = r2_score(y, predicted)
            results.append((r2["VLM (4)"], r2["VLM + prior (5)"]))
        vlm, both = np.array(results).T
        row = {"rated_images_per_fold": 4 * per_block, "per_block": per_block, "draws": len(results),
               "k_candidates": " ".join(map(str, k_values))}
        for key, values in (("vlm", vlm), ("vlm_prior", both), ("difference", both - vlm)):
            row[f"r2_{key}_median"] = np.median(values)
            row[f"r2_{key}_p10"], row[f"r2_{key}_p90"] = np.percentile(values, [10, 90])
        row["draws_where_prior_helps"] = int((both > vlm).sum())
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).round(6).to_csv(TABLES / "check_fewer_rated_images.csv", index=False)


if __name__ == "__main__":
    main()
