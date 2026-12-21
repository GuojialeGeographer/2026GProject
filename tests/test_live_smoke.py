"""The public live-run manifests are templates: without the user's own images they must stop
before any credential lookup, client construction or network traffic."""
from __future__ import annotations

import socket
from pathlib import Path

import pytest

from pyrestore import vlm
from pyrestore.pipeline import run_task

ROOT = Path(__file__).resolve().parents[1]
LIVE_MANIFESTS = [
    ROOT / "data" / "live_smoke" / "manifest.csv",
    ROOT / "data" / "live_smoke" / "manifest.example.csv",
]


@pytest.fixture
def no_outbound(monkeypatch):
    """Record any attempt to read credentials, build a client or open a socket."""
    events: list[str] = []

    def _credentials():
        events.append("credentials")
        raise AssertionError("credentials must not be read")

    def _connect(*args, **kwargs):
        events.append("socket")
        raise AssertionError("no network connection expected")

    monkeypatch.setattr(vlm, "_credentials", _credentials)
    monkeypatch.setattr(socket.socket, "connect", _connect)
    monkeypatch.setattr(socket, "create_connection", _connect)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    return events


@pytest.mark.parametrize("manifest_path", LIVE_MANIFESTS, ids=lambda p: p.name)
@pytest.mark.parametrize("check_files", [True, False])
def test_live_manifests_without_images_fail_before_credentials(
    tmp_path, no_outbound, manifest_path, check_files
):
    assert manifest_path.is_file()
    cfg = {
        "vlm": {"offline": False, "allow_remote_images": True, "cache_db": str(tmp_path / "c.sqlite")},
        "output": {"dir": str(tmp_path / "out")},
    }
    with pytest.raises(FileNotFoundError):
        run_task(
            manifest_path,
            ROOT / "tasks" / "prs11.yaml",
            cfg,
            check_files=check_files,
            make_map=False,
            out_dir=tmp_path / "run",
            cv_features=None,
        )
    assert no_outbound == []
    assert not (tmp_path / "run").exists()


def test_live_manifests_point_inside_the_ignored_image_folder():
    import pandas as pd

    for manifest_path in LIVE_MANIFESTS:
        table = pd.read_csv(manifest_path)
        for value in table["image_path"]:
            assert value.startswith("your_authorised_images/")
            assert not (manifest_path.parent / value).exists()
