"""Prior knowledge in the prompt: no rating of the image itself, of its block or of the held-out block."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyrestore.benchmark import block_predictions, longitude_blocks, most_similar

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def shenzhen():
    script = _script("shenzhen_text_prior")
    table, blocks, similarity = script.load()
    return script, table, blocks, similarity


def test_most_similar_leaves_out_the_own_block_and_the_named_blocks():
    rng = np.random.default_rng(2)
    blocks = np.repeat(np.arange(5), 20)
    similarity = rng.uniform(size=(100, 100))
    similarity[np.equal.outer(blocks, blocks)] += 5.0          # the look-alikes of an image are in its own block
    for image in (0, 37, 99):
        rows = most_similar(similarity, blocks, image, 7, exclude_blocks=[3])
        assert len(rows) == 7 and image not in rows
        assert not np.isin(blocks[rows], [blocks[image], 3]).any()
        assert np.all(np.diff(similarity[image, rows]) <= 0)   # most similar first
    with pytest.raises(ValueError, match="need 30"):
        most_similar(similarity, blocks, 0, 30, exclude_blocks=[1, 2, 3])


def test_no_stored_description_holds_a_rating(shenzhen):
    _, table, _, _ = shenzhen
    assert len(table) == 465 and table["description"].str.len().min() > 100
    assert not table["description"].str.contains(r"\d\.\d\d|indicator|[Ss]core", regex=True).any()
    with pytest.raises(ValueError, match="no rating part"):
        _script("shenzhen_prior_vectors").without_ratings("A street with trees.")
    cut = _script("shenzhen_prior_vectors").without_ratings(
        "A street.\nThe restorative indicator scores are:\n- Being-away: 0.49643\n- Average Score: 0.23061")
    assert cut == "A street."


def test_the_prompt_of_an_image_never_holds_its_own_rating(shenzhen):
    """Change every rating of the image's block and of the held-out block: no prompt may change."""
    script, table, blocks, similarity = shenzhen
    plan = script.jobs(table, blocks, similarity)
    assert len(plan) == 465 * 8 and plan["prompt_sha256"].nunique() < len(plan)
    ratings = list(script.DIMENSIONS.values())
    for held in range(5):
        changed = table.copy()
        changed.loc[blocks == held, ratings] = 0.987              # a value that occurs nowhere in the data
        again = script.jobs(changed, blocks, similarity)
        # images of block `held` (their prompts leave out their own block) and prompts built for held-out block `held`
        safe = ((plan["block"] == held) | (plan["held_out_block"] == held)).to_numpy()
        assert (plan["prompt"].to_numpy()[safe] == again["prompt"].to_numpy()[safe]).all()
        assert not again["prompt"][safe].str.contains("0.99").any()
        assert again["prompt"][~safe & (plan["k"] > 0).to_numpy()].str.contains("0.99").any()   # the others do use them
    without = plan[plan["setting"] == "no_prior"]
    assert not without["prompt"].str.contains("Human ratings|Prior knowledge").any()
    assert (plan[plan["k"] > 0]["prompt"].str.count("Human ratings:") == plan[plan["k"] > 0]["k"]).all()
    # the part after the last heading is the description of the image itself, with no number that looks like a rating
    own = plan["prompt"].str.split("Description of the image to rate: ").str[-1]
    assert (own.to_numpy() == table["description"].repeat(8).to_numpy()).all()
    assert not own.str.contains(r"\d\.\d\d", regex=True).any()


def test_the_two_settings_differ_only_in_the_prior(shenzhen):
    script, table, blocks, similarity = shenzhen
    base = script.base_prompt()
    assert "text description" in base and "{" in base
    description = table["description"].iat[5]
    places = script.similar_places(table, blocks, similarity, 5, 10, int(blocks[5]))
    without, with_prior = script.build_prompt(base, description), script.build_prompt(base, description, places)
    assert with_prior.startswith(base) and with_prior.endswith(without[len(base):])
    prior_part = r"\n\nPrior knowledge:.*?(?=\n\nDescription of the image to rate)"
    assert re.sub(prior_part, "", with_prior, flags=re.S) == without


def test_block_placeholder_reads_the_columns_of_the_held_out_block():
    """A feature built once per held-out block: block h is predicted from the columns made for h only."""
    rng = np.random.default_rng(4)
    n = 150
    table = pd.DataFrame({"lon": np.sort(rng.uniform(113.8, 114.5, n)), "target": rng.uniform(0.2, 0.8, n)})
    blocks = longitude_blocks(table["lon"], 5)
    for h in range(5):
        table[f"f_h{h}"] = table["target"] + rng.normal(scale=0.05, size=n)
    first, _ = block_predictions(table, "target", ["f_h{block}"], blocks, "ridge")
    changed = table.copy()
    changed["f_h2"] = rng.normal(size=n)
    second, _ = block_predictions(changed, "target", ["f_h{block}"], blocks, "ridge")
    assert not np.allclose(first[blocks == 2], second[blocks == 2])
    assert np.allclose(first[blocks != 2], second[blocks != 2])
