import numpy as np
import pandas as pd

from pyrestore.benchmark import compare, longitude_blocks


def _table(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    lon = np.sort(rng.uniform(113.8, 114.5, n))
    signal = rng.normal(size=n)
    return pd.DataFrame({"lon": lon, "useful": signal, "noise": rng.normal(size=n),
                         "target": 0.8 * signal + 0.2 * rng.normal(size=n)})


def test_blocks_are_equal_sized_and_ordered_west_to_east():
    table = _table()
    blocks = longitude_blocks(table["lon"], 5)
    assert [int((blocks == b).sum()) for b in range(5)] == [40] * 5
    assert table.loc[blocks == 0, "lon"].max() < table.loc[blocks == 4, "lon"].min()


def test_useful_feature_beats_noise_and_the_mean_baseline():
    table = _table()
    blocks = longitude_blocks(table["lon"], 5)
    scores, settings, predictions = compare(
        table, "target", {"useful": ["useful"], "noise": ["noise"]}, blocks, models=("ridge",))
    r2 = scores.set_index(["feature_set", "model"])["r2"]
    assert r2[("none", "mean")] <= 0.0
    assert r2[("useful", "ridge")] > 0.8 > r2[("noise", "ridge")]
    assert not np.isnan(predictions[("useful", "ridge", -1)]).any()
    assert len(settings) == 2 * 5 and {"r2_block1", "rmse_block5"} <= set(scores.columns)


def test_spatial_cells_group_neighbours_and_bootstrap_is_repeatable():
    from pyrestore.benchmark import cell_bootstrap, spatial_cells

    lon = pd.Series([113.801, 113.849, 113.851, 114.249])
    lat = pd.Series([22.501, 22.549, 22.501, 22.701])
    cells = spatial_cells(lon, lat, 0.05)
    assert cells[0] == cells[1] and cells[1] != cells[2] and cells.nunique() == 3

    values = np.array([1.0, 3.0, 10.0, 20.0])
    first = cell_bootstrap(cells, lambda idx: values[idx].mean(), n_boot=200, seed=1)
    again = cell_bootstrap(cells, lambda idx: values[idx].mean(), n_boot=200, seed=1)
    assert len(first) == 200 and np.array_equal(first, again)
    # whole cells are drawn: the two images of the first cell always come together
    assert {round(v, 6) for v in first} <= {round(np.mean(c), 6) for c in _cell_means(values)}


def _cell_means(values):
    """Every multiset of three cells drawn from [cell A = rows 0, 1], [cell B = row 2], [cell C = row 3]."""
    from itertools import combinations_with_replacement

    cells = [[values[0], values[1]], [values[2]], [values[3]]]
    return [sum((cells[i] for i in combo), []) for combo in combinations_with_replacement(range(3), 3)]


def _prior_table(n: int = 150, seed: int = 3):
    """Images in five blocks whose look-alikes all sit in their own block."""
    from pyrestore.benchmark import cosine_similarity

    rng = np.random.default_rng(seed)
    lon = np.sort(rng.uniform(113.8, 114.5, n))
    blocks = longitude_blocks(pd.Series(lon), 5)
    centres = np.eye(5)[blocks] * 5.0                      # one direction per block: own-block images look most alike
    vectors = np.hstack([centres, rng.normal(size=(n, 6))])
    table = pd.DataFrame({"lon": lon, "lat": 22.6, "other": rng.normal(size=n), "target": rng.uniform(0.2, 0.8, n)})
    return table, blocks, cosine_similarity(vectors)


def test_similar_place_rating_leaves_out_the_own_block():
    from pyrestore.benchmark import similar_place_rating

    table, blocks, similarity = _prior_table()
    rows = np.arange(len(table))
    marked = np.where(blocks == 2, 1000.0, 0.0)            # if block 2 looked at itself the mean would jump
    prior = similar_place_rating(similarity, marked, blocks, rows, rows, k=5)
    assert np.all(prior[blocks == 2] == 0.0)
    # the nearest neighbour of an image by similarity is in its own block, yet it is never used
    nearest = np.argsort(-(similarity - 2 * np.eye(len(rows))), axis=1)[:, 0]
    assert (blocks[nearest] == blocks).mean() > 0.95
    labels = blocks.astype(float)
    one = similar_place_rating(similarity, labels, blocks, rows, rows, k=1)
    assert np.all(one != labels)


def test_similar_place_rating_needs_k_images_outside_the_block():
    import pytest

    from pyrestore.benchmark import similar_place_rating

    table, blocks, similarity = _prior_table(n=50)
    rows = np.arange(len(table))
    with pytest.raises(ValueError, match="rated images outside block"):
        similar_place_rating(similarity, table["target"].to_numpy(), blocks, rows, rows[blocks == 0], k=3)


def test_prior_predictions_never_see_the_held_out_block():
    """Changing the ratings of a block must not change the predictions made for that block."""
    from pyrestore.benchmark import PRIOR_COLUMN, block_predictions

    table, blocks, similarity = _prior_table()
    changed = table.copy()
    rng = np.random.default_rng(11)
    changed.loc[blocks == 0, "target"] = rng.uniform(5.0, 9.0, int((blocks == 0).sum()))
    for model in ("ridge", "forest"):
        first, settings = block_predictions(table, "target", ["other", PRIOR_COLUMN], blocks, model,
                                            similarity=similarity, prior_k=(2, 5))
        second, _ = block_predictions(changed, "target", ["other", PRIOR_COLUMN], blocks, model,
                                      similarity=similarity, prior_k=(2, 5))
        assert np.allclose(first[blocks == 0], second[blocks == 0])       # a leak would move these
        assert not np.allclose(first[blocks == 1], second[blocks == 1])   # the other blocks do learn from block 0
        assert {s["prior_k"] for s in settings} <= {2, 5}


def test_prior_feature_needs_the_similarity_matrix_and_helps_when_similar_places_agree():
    import pytest

    from pyrestore.benchmark import PRIOR_COLUMN, block_predictions, cosine_similarity, score

    rng = np.random.default_rng(5)
    n = 200
    lon = np.sort(rng.uniform(113.8, 114.5, n))
    blocks = longitude_blocks(pd.Series(lon), 5)
    kind = rng.integers(0, 4, n)                             # four kinds of place, spread over all blocks
    vectors = np.eye(4)[kind] * 4.0 + rng.normal(scale=0.3, size=(n, 4))
    table = pd.DataFrame({"lon": lon, "target": 0.2 + 0.15 * kind + rng.normal(scale=0.03, size=n)})
    with pytest.raises(ValueError, match="similarity matrix"):
        block_predictions(table, "target", [PRIOR_COLUMN], blocks, "ridge")
    predicted, _ = block_predictions(table, "target", [PRIOR_COLUMN], blocks, "ridge",
                                     similarity=cosine_similarity(vectors))
    assert score(table["target"].to_numpy(), predicted, blocks)["r2"] > 0.8


def test_boundary_mask_and_training_mask():
    from pyrestore.benchmark import block_predictions, near_block_boundary

    table, blocks, _ = _prior_table()
    near = near_block_boundary(table["lon"], table["lat"], blocks, km=1.0)
    assert 0 < near.sum() < len(table) / 2
    edge = np.flatnonzero(np.diff(blocks) == 1)              # the two images on either side of each boundary
    gap_km = (table["lon"].to_numpy()[edge + 1] - table["lon"].to_numpy()[edge]) * 111.32 * np.cos(np.radians(22.6))
    assert np.all(near[edge][gap_km < 2.0]) and np.all(near[edge + 1][gap_km < 2.0])
    everything, _ = block_predictions(table, "target", ["other"], blocks, "ridge")
    masked, _ = block_predictions(table, "target", ["other"], blocks, "ridge", train_mask=~near)
    assert not np.isnan(masked).any() and not np.allclose(everything, masked)
