"""Prepare the local demo tables from the original Barcelona sample workspace.

Writes a 12-row manifest and the corresponding *derived* CV/VLM tables to `data/demo/` so the
framework demo notebook and the `pyrestore.run_task` walkthrough execute fully offline.

The script never copies photographs into `data/demo/`. The Barcelona source download supplied
no redistribution licence, so the tracked `data/demo/images/` folder holds flat-colour placeholder
JPEGs with the original file names. Existing placeholders are left byte-for-byte unchanged; a
missing placeholder is recreated as a neutral grey 96x64 JPEG that carries no source pixels.
Copies of the source photographs are written only when `--images-out DIR` is given, and DIR must
lie outside the repository or under the git-ignored `outputs/` folder.

This is a one-time data-preparation script kept for provenance; it reads from the original,
unshipped source workspace (not part of this repository) and its output already ships under
`data/demo/`. It is not part of the reproducible pipeline a fresh clone needs to run.

Usage (from the repository root):
    .venv/bin/python scripts/prepare_demo.py [SAMPLE_DIR [DERIVED_DIR]] [--images-out DIR]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_SAMPLE_DIR = ROOT.parent / "barcelona_sample_source" / "data" / "demo" / "barcelona_sample"
DEFAULT_DERIVED_DIR = ROOT.parent / "barcelona_sample_source" / "outputs" / "barcelona"
N_IMAGES = 12
PLACEHOLDER_SIZE = (96, 64)
PLACEHOLDER_COLOUR = (128, 128, 128)


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def check_images_out(images_out: Path, repo_root: Path = ROOT) -> Path:
    """Return the resolved copy destination, or raise if it could end up tracked by git."""
    target = images_out.expanduser().resolve()
    root = repo_root.resolve()
    if _is_within(target, root) and not _is_within(target, root / "outputs"):
        raise ValueError(
            f"--images-out {target} is inside the repository; source photographs may only be "
            f"copied outside it or under {root / 'outputs'} (git-ignored)."
        )
    return target


def _write_placeholder(path: Path) -> None:
    from PIL import Image

    Image.new("RGB", PLACEHOLDER_SIZE, PLACEHOLDER_COLOUR).save(path, format="JPEG", quality=90)


def prepare(
    sample_dir: Path,
    derived_dir: Path,
    demo_dir: Path,
    *,
    images_out: Path | None = None,
    repo_root: Path = ROOT,
) -> int:
    manifest_src = sample_dir / "manifest.csv"
    cv_src = derived_dir / "cv_features.csv"
    vlm_src = derived_dir / "vlm_scores.csv"
    missing = [str(p) for p in (manifest_src, cv_src, vlm_src) if not p.exists()]
    if missing:
        print("Required source files not found (run from the GProject workspace):")
        for p in missing:
            print("  -", p)
        return 1
    copy_dir = check_images_out(images_out, repo_root) if images_out is not None else None

    import pandas as pd

    placeholders_dir = demo_dir / "images"
    placeholders_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_src)
    cv = pd.read_csv(cv_src)
    vlm = pd.read_csv(vlm_src)

    subset = manifest.head(N_IMAGES).copy()
    created = copied = 0
    for row in subset.itertuples():
        src = sample_dir / row.image_path
        if not src.exists():
            print(f"missing image, skipping {row.image}: {src}")
            subset = subset[subset.image != row.image]
            continue
        name = Path(row.image_path).name
        placeholder = placeholders_dir / name
        if not placeholder.exists():
            _write_placeholder(placeholder)
            created += 1
        if copy_dir is not None:
            copy_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, copy_dir / name)
            copied += 1
    subset["image_path"] = subset["image_path"].map(lambda p: f"images/{Path(p).name}")
    subset.to_csv(demo_dir / "manifest.csv", index=False)

    ids = set(subset["image"])
    # The source derived tables are keyed by an `image` column and use capitalised
    # ART dimension names; rename both so the demo tables match the current prs11 task contract.
    vlm_rename = {
        "image": "capture_id",
        "vlm_Being-away": "vlm_being_away",
        "vlm_Coherence": "vlm_coherence",
        "vlm_Scope": "vlm_scope",
        "vlm_Fascination": "vlm_fascination",
        "vlm_restorative": "vlm_restorative_average",
    }
    cv_rename = {"image": "capture_id"}
    cv[cv["image"].isin(ids)].rename(columns=cv_rename).to_csv(
        demo_dir / "cv_features.csv", index=False
    )
    vlm[vlm["image"].isin(ids)].rename(columns=vlm_rename).to_csv(
        demo_dir / "vlm_scores.csv", index=False
    )

    print(f"demo tables ready: {len(subset)} rows -> {demo_dir}")
    print(f"placeholders created: {created} (existing placeholders left unchanged)")
    if copy_dir is not None:
        print(f"source photographs copied outside the tracked tree: {copied} -> {copy_dir}")
    print("notebook 01 and `pyrestore.run_task(..., cv_features=..., vlm_scores=...)` now work offline")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample_dir", nargs="?", type=Path, default=DEFAULT_SAMPLE_DIR)
    parser.add_argument("derived_dir", nargs="?", type=Path, default=DEFAULT_DERIVED_DIR)
    parser.add_argument(
        "--images-out",
        type=Path,
        default=None,
        help="optional folder for local copies of the source photographs (outside the repository "
        "or under outputs/)",
    )
    args = parser.parse_args(argv)
    try:
        return prepare(
            args.sample_dir, args.derived_dir, ROOT / "data" / "demo", images_out=args.images_out
        )
    except ValueError as exc:
        print(exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
