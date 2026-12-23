"""A manifest whose image files are missing must stop before any credential lookup, client
construction, model download or network traffic."""
from __future__ import annotations

import socket
from pathlib import Path

import pytest

from pyrestore import vlm
from pyrestore.pipeline import run_task

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def manifest_path(tmp_path):
    """Two records that point to image files which do not exist."""
    path = tmp_path / "data" / "manifest.csv"
    path.parent.mkdir()
    path.write_text(
        "site_id,capture_id,image_path,lon,lat\n"
        "s1,c1,images/missing_1.jpg,9.2050,45.4746\n"
        "s2,c2,images/missing_2.jpg,9.2060,45.4750\n",
        encoding="utf-8",
    )
    return path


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


@pytest.mark.parametrize("check_files", [True, False])
def test_missing_images_fail_before_credentials(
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


class _RecordingOpenAI:
    """Stand-in for ``openai.OpenAI``: records construction and any request attempt."""

    events: list[str] = []

    def __init__(self, **kwargs):
        self.events.append("client")

    @property
    def chat(self):
        self.events.append("request")
        raise AssertionError("no request expected")


def test_missing_images_stop_before_credentials_with_both_checks_off(
    tmp_path, no_outbound, monkeypatch, manifest_path
):
    """check_files=False and content_addressed_cache=False: nothing reads the files before the VLM
    stage, so analyse_images itself must stop each record before credentials or a client."""
    import openai

    _RecordingOpenAI.events = []
    monkeypatch.setattr(openai, "OpenAI", _RecordingOpenAI)
    cfg = {
        "vlm": {
            "offline": False,
            "allow_remote_images": True,
            "content_addressed_cache": False,
            "cache_db": str(tmp_path / "c.sqlite"),
        },
        "output": {"dir": str(tmp_path / "out")},
    }
    result = run_task(
        manifest_path,
        ROOT / "tasks" / "prs11.yaml",
        cfg,
        check_files=False,
        make_map=False,
        out_dir=tmp_path / "run",
    )
    scores = result["vlm_scores"]
    assert len(scores) == 2
    assert scores["vlm_status"].eq("error").all()
    assert scores["vlm_error"].str.startswith("image file(s) not found").all()
    assert no_outbound == []
    assert _RecordingOpenAI.events == []


def test_injected_client_receives_no_request_for_missing_images(tmp_path, no_outbound, manifest_path):
    from tests.conftest import FakeVLMClient, prs11_reply

    client = FakeVLMClient(prs11_reply())
    cfg = {
        "vlm": {"offline": False, "content_addressed_cache": False, "cache_db": str(tmp_path / "c.sqlite")},
        "output": {"dir": str(tmp_path / "out")},
    }
    result = run_task(
        manifest_path,
        ROOT / "tasks" / "prs11.yaml",
        cfg,
        check_files=False,
        make_map=False,
        out_dir=tmp_path / "run",
        vlm_client=client,
    )
    assert result["vlm_scores"]["vlm_status"].eq("error").all()
    assert client.calls == 0
    assert no_outbound == []
