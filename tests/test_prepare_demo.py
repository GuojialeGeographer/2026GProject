"""scripts/prepare_demo.py must never write source photographs into the tracked demo folder."""
from __future__ import annotations

import hashlib
import importlib.util
import shutil
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("prepare_demo", ROOT / "scripts" / "prepare_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fake_source(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    """A made-up source workspace: textured 'photographs' plus derived tables."""
    sample = tmp_path / "source" / "sample"
    derived = tmp_path / "source" / "derived"
    (sample / "imgs").mkdir(parents=True)
    derived.mkdir(parents=True)
    names = ["barcelona_0029.jpg", "barcelona_0039.jpg", "fresh_0001.jpg"]
    rows = []
    for i, name in enumerate(names):
        img = Image.effect_noise((320, 200), 40 + i).convert("RGB")
        img.save(sample / "imgs" / name, format="JPEG")
        rows.append({"image": f"id{i}", "image_path": f"imgs/{name}", "lon": 2.16, "lat": 41.39})
    pd.DataFrame(rows).to_csv(sample / "manifest.csv", index=False)
    pd.DataFrame({"image": ["id0", "id1", "id2"], "GVI": [0.1, 0.2, 0.3]}).to_csv(
        derived / "cv_features.csv", index=False
    )
    pd.DataFrame({"image": ["id0", "id1", "id2"], "vlm_Scope": [3, 4, 5]}).to_csv(
        derived / "vlm_scores.csv", index=False
    )
    return sample, derived, names


def test_existing_placeholders_unchanged_and_no_source_pixels_written(tmp_path):
    script = _load_script()
    sample, derived, names = _fake_source(tmp_path)
    repo = tmp_path / "repo"
    demo = repo / "data" / "demo"
    (demo / "images").mkdir(parents=True)
    for name in names[:2]:
        shutil.copy2(ROOT / "data" / "demo" / "images" / name, demo / "images" / name)
    before = {name: _digest(demo / "images" / name) for name in names[:2]}
    source_digests = {_digest(sample / "imgs" / name) for name in names}

    assert script.prepare(sample, derived, demo, repo_root=repo) == 0

    for name, digest in before.items():
        assert _digest(demo / "images" / name) == digest
    written = {_digest(path) for path in (demo / "images").iterdir()}
    assert not written & source_digests
    with Image.open(demo / "images" / names[2]) as created:
        assert created.size == script.PLACEHOLDER_SIZE
    manifest = pd.read_csv(demo / "manifest.csv")
    assert manifest["image_path"].tolist() == [f"images/{name}" for name in names]


@pytest.mark.parametrize("inside", ["data/demo/images", "data/live_smoke", "."])
def test_images_out_inside_tracked_tree_is_refused(tmp_path, inside):
    script = _load_script()
    sample, derived, _ = _fake_source(tmp_path)
    repo = tmp_path / "repo"
    demo = repo / "data" / "demo"
    demo.mkdir(parents=True)
    with pytest.raises(ValueError, match="inside the repository"):
        script.prepare(sample, derived, demo, images_out=repo / inside, repo_root=repo)
    assert not (demo / "manifest.csv").exists()


def test_images_out_outside_repository_receives_the_copies(tmp_path):
    script = _load_script()
    sample, derived, names = _fake_source(tmp_path)
    repo = tmp_path / "repo"
    demo = repo / "data" / "demo"
    demo.mkdir(parents=True)
    for target in (tmp_path / "local_photos", repo / "outputs" / "demo_photos"):
        assert script.prepare(sample, derived, demo, images_out=target, repo_root=repo) == 0
        assert sorted(p.name for p in target.iterdir()) == sorted(names)
