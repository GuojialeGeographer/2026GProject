"""The upload page: consent, metadata stripping, fallbacks. The scoring service is faked; no network."""
from __future__ import annotations

import base64
import importlib.util
import io
from pathlib import Path

import pytest
from PIL import Image

from pyrestore.vlm import image_data_url

from .conftest import FakeVLMClient, prs11_reply

APP = Path(__file__).resolve().parents[1] / "upload_app.py"
spec = importlib.util.spec_from_file_location("upload_app", APP)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def photo(gps: bool = False, north_m: float = 0.0, taken: str | None = None, shade: int = 140) -> bytes:
    """A plain photo; ``north_m`` moves its position north of 45.475 N, 9.2 E, ``shade`` tells photos apart."""
    image, exif = Image.new("RGB", (2400, 1800), (60, shade, 80)), Image.Exif()
    if gps:
        exif[0x8825] = {1: "N", 2: (45.0, 28.0, 30.0 + north_m / 30.87), 3: "E", 4: (9.0, 12.0, 0.0)}
    if taken:
        exif[0x0132] = taken
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PYRESTORE_UPLOAD_MODEL", raising=False)
    monkeypatch.delenv("PYRESTORE_UPLOAD_MAX_PHOTOS", raising=False)
    monkeypatch.chdir(tmp_path)  # so that no .env is picked up


def test_scores_indicators_and_map(fake_cv_extractor, tmp_path, monkeypatch):
    client = FakeVLMClient(prs11_reply(0.2, 0.4, 0.6, 0.8))
    sent = []
    create = client._create
    client._create = lambda **kwargs: (sent.append(kwargs), create(**kwargs))[1]

    segmented = []

    def extractor(path, cfg):
        with Image.open(path) as image:
            segmented.append(image.size)
        return fake_cv_extractor(path, cfg)

    upload = photo(gps=True)
    result = app.analyse([("a.jpg", upload), ("a.jpg", photo())], send=True, client=client, extractor=extractor)

    table = result["table"]
    assert client.calls == 2 and result["notes"] == []
    assert table["PRS-11 mean"].tolist() == pytest.approx([0.5, 0.5])
    assert table["Green view (GVI)"].tolist() == pytest.approx([0.3, 0.3])
    assert table.loc[0, "lat"] == pytest.approx(45.475) and table.loc[0, "lon"] == pytest.approx(9.2)
    assert table["lat"].isna().tolist() == [False, True]
    assert "1. a.jpg" in result["map"] and "2. a.jpg" not in result["map"]
    assert sent[0]["model"] == "gpt-6-luna"
    url = sent[0]["messages"][0]["content"][1]["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as received:
        assert not received.getexif() and max(received.size) <= 1024
    assert url == image_data_url(io.BytesIO(upload))  # the picture a run of the pipeline would send
    assert segmented == [(1600, 1200)] * 2  # segmentation reads a smaller copy of a large photo
    assert list(tmp_path.iterdir()) == []  # no cache, no copy of the photos
    monkeypatch.setenv("PYRESTORE_UPLOAD_MODEL", "local-test-model")
    app.analyse([("a.jpg", upload)], send=True, client=client, extractor=extractor)
    assert sent[-1]["model"] == "local-test-model"


def test_nothing_is_sent_without_consent(fake_cv_extractor):
    client = FakeVLMClient(prs11_reply())
    result = app.analyse([("a.jpg", photo())], send=False, client=client, extractor=fake_cv_extractor)
    assert client.calls == 0 and result["map"] is None
    assert result["table"]["PRS-11 mean"].isna().all()
    assert "did not tick" in result["notes"][0]


def test_without_key_or_model(fake_cv_extractor, monkeypatch):
    assert not app._has_key()
    monkeypatch.setenv("OPENAI_API_KEY", "your-key-here")
    assert not app._has_key()
    result = app.analyse([("a.jpg", photo()), ("bad.jpg", b"not an image")], send=True,
                         extractor=fake_cv_extractor)
    assert result["table"]["Sky share"].tolist() == pytest.approx([0.2])
    assert any("bad.jpg" in note for note in result["notes"])
    assert any("OPENAI_API_KEY" in note for note in result["notes"])

    def missing(path, cfg):
        raise ImportError("No module named 'torch'")

    result = app.analyse([("a.jpg", photo(gps=True))], send=True, client=FakeVLMClient(prs11_reply()),
                         extractor=missing)
    assert "No module named 'torch'" in result["notes"][0]
    assert result["table"]["Enclosure"].isna().all() and result["table"]["PRS-11 mean"].notna().all()
    assert result["map"]


def test_failed_request_does_not_show_the_key(fake_cv_extractor):
    client = FakeVLMClient("", fail_when=lambda sent: True)
    client._create = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("Incorrect API key: sk-abc123"))
    result = app.analyse([("a.jpg", photo())], send=True, client=client, extractor=fake_cv_extractor)
    assert any("sk-***" in note for note in result["notes"])
    assert not any("abc123" in note for note in result["notes"])


def test_check_proposes_to_leave_out_unreadable_blurred_and_close_photos():
    files = [("d.jpg", photo(gps=True, north_m=200.0, taken="2026:06:01 10:03:00", shade=160)),
             ("a.jpg", photo(gps=True, taken="2026:06:01 10:00:00", shade=40)),
             ("b.jpg", photo(gps=True, north_m=20.0, taken="2026:06:01 10:01:00", shade=80)),
             ("c.jpg", photo(gps=True, north_m=100.0, taken="2026:06:01 10:02:00", shade=120)),
             ("notes.jpg", b"not an image"),
             ("e.jpg", photo(shade=200))]
    sharp = {4: 900.0, 1: 1000.0, 2: 1100.0, 3: 200.0, 5: 1200.0}       # by shade / 40; c is below the limit of 250

    def measure(path):
        with Image.open(path) as image:
            return sharp[round(image.getpixel((0, 0))[1] / 40)]

    reasons, notes = app.check(files, measure=measure)
    assert notes == []
    assert reasons[1] == "" and reasons[0] == "" and reasons[5] == ""     # first by time; 200 m away; no position
    assert reasons[2] == "20 m from a.jpg, closer than 50 m"
    assert reasons[3].startswith("blurred (sharpness 200, below a quarter of the median 1000")
    assert reasons[4] == "cannot be read as an image"

    def missing(path):
        raise ImportError("No module named 'cv2'")

    reasons, notes = app.check(files, measure=missing)                    # without OpenCV the other checks still run
    assert "Blur was not checked" in notes[0] and reasons[3] == "" and reasons[2].startswith("20 m from a.jpg")


def test_check_of_two_photos_does_not_judge_blur_and_needs_positions_for_the_distance():
    def measure(path):
        raise AssertionError("one or two photos have no median to compare with")

    close = [("a.jpg", photo(gps=True)), ("b.jpg", photo(gps=True, north_m=10.0))]
    assert app.check(close, measure=measure) == (["", "10 m from a.jpg, closer than 50 m"], [])    # file name order
    assert app.check([("a.jpg", photo()), ("b.jpg", photo(gps=True))], measure=measure) == (["", ""], [])
    assert app.check([("bad.jpg", b"")], measure=measure) == (["cannot be read as an image"], [])


def test_page_renders(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not page.exception
    assert not page.checkbox[0].value and page.button[0].disabled
    assert page.get("file_uploader")[0].proto.label == "Photos (JPG or PNG, up to 50)"
    monkeypatch.setenv("PYRESTORE_UPLOAD_MAX_PHOTOS", "200")
    assert page.run().get("file_uploader")[0].proto.label == "Photos (JPG or PNG, up to 200)"


def test_upload_limit_is_set_when_the_page_starts(monkeypatch):
    assert app.max_photos() == 50
    for value in ("0", "-5", "12.5", "many"):
        monkeypatch.setenv("PYRESTORE_UPLOAD_MAX_PHOTOS", value)
        assert app.max_photos() == 50
    monkeypatch.setenv("PYRESTORE_UPLOAD_MAX_PHOTOS", "200")
    assert app.max_photos() == 200
