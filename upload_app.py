"""Local upload page: upload street photos, get three visual indicators and PRS-11 scores.

    uv run streamlit run upload_app.py
    PYRESTORE_UPLOAD_MAX_PHOTOS=200 uv run streamlit run upload_app.py    # more than 50 photos per upload

The page runs on the user's own computer. Before the analysis it checks the photos with the rules of
the Milan case (pyrestore.manifest) and proposes to leave out those that cannot be read, are blurred
or were taken within 50 m of a photo that is kept. The user decides; only the photos that stay are
analysed and, with consent, sent to the scoring service.
"""
from __future__ import annotations

import io
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from PIL import Image, ImageOps

from pyrestore.config import load_config
from pyrestore.cv import extract_cv_batch
from pyrestore.manifest import SPACING_M, blur_threshold, sharpness, spaced, utm_xy
from pyrestore.map import photo_map
from pyrestore.vlm import load_task, score_vlm_batch

ROOT = Path(__file__).resolve().parent
MAX_PHOTOS = 50  # default for one upload; PYRESTORE_UPLOAD_MAX_PHOTOS changes it when the page is started
MAX_SIDE = 1600  # segmentation memory grows with the pixel count
INDICATORS = {"GVI": "Green view (GVI)", "SVF": "Sky share", "enclosure": "Enclosure"}
SCORES = {
    "vlm_being_away": "Being away",
    "vlm_coherence": "Coherence",
    "vlm_scope": "Scope",
    "vlm_fascination": "Fascination",
    "vlm_restorative_average": "PRS-11 mean",
}
MEANING = (
    "All values run from 0 to 1: the three indicators are shares of pixels (vegetation; sky; building + wall + "
    "fence), while the PRS-11 scores are a vision-language model's estimate of how restorative the view looks, "
    "not a rating by people or a health measure."
)


def max_photos() -> int:
    """Photos accepted in one upload: PYRESTORE_UPLOAD_MAX_PHOTOS when it is a positive whole number, else 50."""
    load_dotenv(Path.cwd() / ".env")
    value = os.environ.get("PYRESTORE_UPLOAD_MAX_PHOTOS", "").strip()
    return int(value) if value.isdecimal() and int(value) > 0 else MAX_PHOTOS


def gps_position(image: Image.Image) -> tuple[float, float] | None:
    """Return (lon, lat) from the EXIF GPS tags, or None."""
    tags = image.getexif().get_ifd(0x8825)
    try:
        lat, lon = (sum(float(v) / 60**i for i, v in enumerate(tags[key])) for key in (2, 4))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    lat, lon = -lat if tags.get(1) == "S" else lat, -lon if tags.get(3) == "W" else lon
    valid = -90 <= lat <= 90 and -180 <= lon <= 180 and (lat, lon) != (0, 0)  # NaN fails the ranges
    return (lon, lat) if valid else None


def taken_at(image: Image.Image) -> str | None:
    """Capture time from the EXIF tags (DateTimeOriginal, else DateTime), or None."""
    exif = image.getexif()
    return exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132) or None


def prepare(files: list[tuple[str, bytes]], folder: Path) -> tuple[pd.DataFrame, list[str]]:
    """Write an upright copy of every photo without its metadata; keep the position apart.

    The copy is lossless and keeps the size of the upload, so a scoring request holds the same picture
    as a run of the pipeline on the photo itself: ``image_data_url`` downsizes it once and encodes it
    once. Segmentation reads a smaller copy when the photo is larger than ``MAX_SIDE``.
    """
    rows, notes = [], []
    for number, (name, data) in enumerate(files, start=1):
        try:
            with Image.open(io.BytesIO(data)) as source:
                position, taken = gps_position(source), taken_at(source)
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            notes.append(f"{name} could not be read as an image and was skipped.")
            continue
        image.info.clear()  # no EXIF (GPS, device, time) in the copies that are analysed and sent
        file = cv_file = f"{number}.png"
        image.save(folder / file, compress_level=1)
        if max(image.size) > MAX_SIDE:
            cv_file = f"{number}_small.png"
            image.thumbnail((MAX_SIDE, MAX_SIDE))
            image.save(folder / cv_file, compress_level=1)
        lon, lat = position or (None, None)
        rows.append({"capture_id": f"{number}. {name}", "image_path": str(folder / file), "name": name,
                     "taken": taken, "cv_path": str(folder / cv_file), "file": file, "lon": lon, "lat": lat,
                     "upload": number - 1})
    return pd.DataFrame(rows), notes


def check(files: list[tuple[str, bytes]], *, measure=sharpness) -> tuple[list[str], list[str]]:
    """Why each uploaded photo should be left out ("" for a photo that is fine), and notes on checks not made.

    The rules are those of the Milan case. A photo is blurred when its sharpness is below a quarter of the
    median of this upload; with one or two photos there is no group to compare with, so blur is not checked.
    Photos with a position are then taken in the order of their capture time (file name when a time is
    missing), and one is proposed for leaving out when it lies within 50 m of a photo that is kept. Whether a
    picture shows a street is not checked. ``measure`` replaces the sharpness function in tests.
    """
    reasons, notes = [""] * len(files), []
    with tempfile.TemporaryDirectory(prefix="pyrestore-check-") as tmp:
        photos, _ = prepare(files, Path(tmp))
        readable = set(photos["upload"]) if len(photos) else set()
        for i in range(len(files)):
            if i not in readable:
                reasons[i] = "cannot be read as an image"
        if len(photos) >= 3:
            try:
                values = np.array([measure(path) for path in photos["image_path"]])
            except ImportError:
                notes.append("Blur was not checked: OpenCV is not installed (uv sync --extra app --extra cv).")
            else:
                limit = blur_threshold(values)
                for i, value in zip(photos["upload"], values, strict=True):
                    if value < limit:
                        reasons[i] = (f"blurred (sharpness {value:.0f}, below a quarter of the median "
                                      f"{np.median(values):.0f} of this upload)")
    if not len(photos):
        return reasons, notes
    located = photos[photos["lon"].notna() & np.array([reasons[i] == "" for i in photos["upload"]])]
    if len(located) >= 2:
        by_time = located["taken"].notna().all()
        located = located.sort_values(["taken", "name"] if by_time else ["name"], kind="stable")
        x, y = utm_xy(located["lon"], located["lat"])
        keep = spaced(x, y, SPACING_M)
        for k in np.flatnonzero(~keep):
            distance = np.hypot(x[keep] - x[k], y[keep] - y[k])
            nearest = int(np.argmin(distance))
            other = located["name"][keep].iloc[nearest]
            reasons[located["upload"].iloc[k]] = (f"{distance[nearest]:.0f} m from {other}, "
                                                  f"closer than {SPACING_M:.0f} m")
    return reasons, notes


def _redact(message: str) -> str:
    """Endpoint errors can echo part of the key."""
    return re.sub(r"sk-[^\s'\"]+", "sk-***", message)


def _has_key() -> bool:
    load_dotenv(Path.cwd() / ".env")
    return os.environ.get("OPENAI_API_KEY", "").strip() not in ("", "your-key-here")


def analyse(files: list[tuple[str, bytes]], *, send: bool, client=None, extractor=None) -> dict:
    """Indicators for every photo, and PRS-11 scores only when ``send`` (the user's consent) is true.

    Nothing is kept on disk: copies live in a temporary folder and the reply cache is off.
    ``client`` and ``extractor`` replace the scoring service and the segmentation model in tests.
    """
    load_dotenv(Path.cwd() / ".env")
    cfg = load_config(ROOT / "config" / "milan.yaml",
                      {"vlm": {"offline": False, "allow_remote_images": send, "cache_db": ""}})
    if model := os.environ.get("PYRESTORE_UPLOAD_MODEL", "").strip():
        cfg["vlm"]["model"] = model
    with tempfile.TemporaryDirectory(prefix="pyrestore-upload-") as tmp:
        folder = Path(tmp)
        manifest, notes = prepare(files, folder)
        if manifest.empty:
            return {"table": None, "notes": notes, "map": None}
        table = manifest.set_index("capture_id")

        cv = extract_cv_batch(manifest.assign(image_path=manifest["cv_path"]), cfg, extractor=extractor)
        cv = cv.set_index("capture_id")
        table = table.join(cv.reindex(columns=list(INDICATORS)))
        if (cv["cv_status"] == "error").any():
            reason = cv.loc[cv["cv_status"] == "error", "cv_error"].iloc[0]
            notes.append(f"Visual indicators are missing: the segmentation model did not run ({reason}). "
                         "Install it with: uv sync --extra app --extra cv")

        if not send:
            notes.append("No PRS-11 scores: you did not tick the box, so no photo left this computer.")
        elif client is None and not _has_key():
            notes.append("No PRS-11 scores: OPENAI_API_KEY is not set, so there is no scoring service to ask.")
        else:
            task = load_task(ROOT / "tasks" / "prs11.yaml")
            vlm = score_vlm_batch(manifest, task, cfg, client=client).set_index("capture_id")
            table = table.join(vlm.reindex(columns=[*SCORES, "vlm_model"]))
            for photo, error in vlm.loc[vlm["vlm_status"] == "error", "vlm_error"].items():
                notes.append(f"No PRS-11 scores for {photo}: {_redact(error)}")

        table = table.reindex(columns=["file", *INDICATORS, *SCORES, "vlm_model", "lon", "lat"]).reset_index()
        table = table.rename(columns={"capture_id": "photo", **INDICATORS, **SCORES})

        map_html = None
        for value in ("PRS-11 mean", INDICATORS["GVI"]):
            located = table.dropna(subset=["lon", "lat", value])
            if not located.empty:
                out = photo_map(located, value, folder / "map.html", image_dir=tmp, image_col="file",
                                id_col="photo", legend_title=value)
                map_html = Path(out).read_text(encoding="utf-8")
                break
    return {"table": table.drop(columns="file"), "notes": notes, "map": map_html}


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="PyRestore photo scoring", layout="wide")
    st.title("PyRestore photo scoring")
    st.write("Upload street-level photos to get green view, sky share, enclosure and four PRS-11 scores. "
             "This page runs on your own computer.")
    st.info(
        "**Before you upload.** For PRS-11 scores, a copy of each photo, without its metadata, is sent to an "
        "external scoring service. It happens only if you tick the box. Do not send photos in which people or "
        "number plates can be recognised. Uploads are not saved. If a photo has GPS, the map loads "
        "OpenStreetMap tiles around that place."
    )
    send = st.checkbox("I agree that my photos are sent to the scoring service")
    limit = max_photos()
    uploads = st.file_uploader(f"Photos (JPG or PNG, up to {limit})", type=["jpg", "jpeg", "png"],
                               accept_multiple_files=True)
    if len(uploads) > limit:
        st.error(f"Please upload at most {limit} photos at a time.")
        return
    files, ids = [(u.name, u.getvalue()) for u in uploads], [u.file_id for u in uploads]
    if uploads and st.session_state.get("checked", (None, None))[0] != ids:      # checked once for a set of uploads
        with st.spinner("Checking the photos..."):
            st.session_state.checked = (ids, check(files))
    reasons, check_notes = st.session_state.checked[1] if uploads else ([], [])
    keep = [True] * len(files)
    if any(reasons):
        st.subheader("Check before the analysis")
        st.write("Untick to keep a flagged photo. Unreadable files are always excluded. Nothing is deleted, and a "
                 "photo that is left out is not analysed and not sent.")
        for i, reason in enumerate(reasons):
            if reason:
                unreadable = reason.startswith("cannot be read")
                keep[i] = not st.checkbox(f"Leave out {files[i][0]}: {reason}", value=True, key=f"leave-{ids[i]}",
                                          disabled=unreadable)
    for note in check_notes:
        st.caption(note)
    kept = [file for file, stays in zip(files, keep, strict=True) if stays]
    if uploads:
        st.write(f"{len(kept)} of {len(files)} photos will be analysed. "
                 + (f"With your agreement above, copies of these {len(kept)} photos are sent to the scoring service."
                    if send and _has_key() else "No photo will be sent to the scoring service."))
    # A result belongs to one set of photos and one consent choice; reruns never send photos again.
    current = (send, ids, keep)
    if st.button("Analyse", type="primary", disabled=not kept):
        with st.spinner("Analysing..."):
            result = analyse(kept, send=send)
        st.session_state.result = (current, result)
    stored_for, result = st.session_state.get("result", (None, None))
    if stored_for != current:
        return

    for note in result["notes"]:
        st.warning(note)
    table = result["table"]
    if table is None:
        return
    st.subheader("Results")
    st.caption(MEANING)
    shown = table.drop(columns=["lon", "lat", "vlm_model"]).dropna(axis=1, how="all")
    st.dataframe(shown, hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.2f") for c in shown.columns if c != "photo"})
    st.download_button("Download results (CSV)", table.to_csv(index=False), "pyrestore_results.csv", "text/csv")
    if result["map"]:
        st.subheader("Where the photos were taken")
        st.iframe(result["map"], height=520)


if __name__ == "__main__":
    main()
