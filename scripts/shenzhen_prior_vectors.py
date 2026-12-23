"""Shenzhen: take the published CLIP image vectors and image descriptions of the 465 images.

    uv run python scripts/shenzhen_prior_vectors.py /path/to/VLM_restorative-quality/clip_embeddings.npy

The source file belongs to the data package of Ma and Kwan (2026). It is a NumPy file that holds a
pickled dictionary, so it is not opened with ``allow_pickle=True``: the reader below accepts NumPy
arrays and data types only and stops at anything else. Two tables are written:

- data/shenzhen/clip_image_vectors.npz with ``capture_id`` (text) and ``vector`` (float32,
  465 x 512), which loads without pickle;
- data/shenzhen/image_descriptions.csv with ``capture_id`` and ``description``. A published text is
  a description of the picture followed by a list of ratings; only the description is kept, so no
  description carries a rating.
"""
from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shenzhen"
ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
           ("numpy._core.multiarray", "_reconstruct"), ("_codecs", "encode")}


class NumpyOnly(pickle.Unpickler):
    """Unpickler that can build NumPy arrays and nothing else."""

    def find_class(self, module: str, name: str):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refused to load {module}.{name}")
        return super().find_class(module, name)


def read_dictionary(path: Path) -> dict:
    with open(path, "rb") as stream:
        version = np.lib.format.read_magic(stream)
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        header(stream)
        return NumpyOnly(stream).load().item()


RATING_PART = "The restorative indicator scores are"


def without_ratings(text: str) -> str:
    """The description part of a published text, without the list of ratings that follows it."""
    if RATING_PART not in text:
        raise ValueError(f"no rating part found in: {text[:60]!r}")
    description = " ".join(text.split(RATING_PART)[0].split())
    if re.search(r"\d\.\d{3}|[Ss]core", description):
        raise ValueError(f"the description still looks like it holds a rating: {description[-80:]!r}")
    return description


def main() -> None:
    source = Path(sys.argv[1])
    content = read_dictionary(source)
    names = [str(p).replace("\\", "/").split("/")[-1] for p in content["image_paths"]]
    vectors = np.asarray(content["image_embeddings"], dtype=np.float32).reshape(len(names), -1)
    table = pd.DataFrame({"capture_id": names, "row": range(len(names))}).drop_duplicates("capture_id")
    manifest = pd.read_csv(DATA / "manifest.csv")[["capture_id"]]
    kept = manifest.merge(table, on="capture_id", how="left", validate="one_to_one")
    if kept["row"].isna().any():
        raise SystemExit(f"{int(kept['row'].isna().sum())} of the {len(kept)} images have no vector in the source file")
    out = vectors[kept["row"].astype(int).to_numpy()]
    np.savez_compressed(DATA / "clip_image_vectors.npz", capture_id=kept["capture_id"].to_numpy(dtype=str), vector=out)
    texts = [without_ratings(str(content["texts"][row])) for row in kept["row"].astype(int)]
    pd.DataFrame({"capture_id": kept["capture_id"], "description": texts}).to_csv(
        DATA / "image_descriptions.csv", index=False)
    print(f"source: {len(names)} vectors of length {vectors.shape[1]}; kept {len(out)} for the manifest")
    print(f"descriptions: {len(texts)}, {min(map(len, texts))} to {max(map(len, texts))} characters")
    print("norms:", float(np.linalg.norm(out, axis=1).min().round(3)), "to", float(np.linalg.norm(out, axis=1).max().round(3)))


if __name__ == "__main__":
    main()
