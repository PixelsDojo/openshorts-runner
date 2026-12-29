import io
import os
import sys
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from runner.download import is_drive_url, is_youtube_url, parse_drive_id
from runner.errors import classify_download_error, scrub


def test_parse_drive_ids_from_campaign_links():
    assert parse_drive_id("https://drive.google.com/file/d/1ByXPIeVMFST3ap-_QfUepOhXRznFfYoF/view") == "1ByXPIeVMFST3ap-_QfUepOhXRznFfYoF"
    assert parse_drive_id("https://drive.usercontent.google.com/download?id=1r2XSS-jCDc2jBr1A2-8RXN618wgtFsb7&export=download&confirm=t") == "1r2XSS-jCDc2jBr1A2-8RXN618wgtFsb7"
    assert is_drive_url("https://drive.google.com/uc?id=abc")
    assert is_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    assert not is_youtube_url("https://drive.google.com/file/d/abc/view")


def test_drive_429_message_is_clear_for_max():
    err = classify_download_error(
        "ERROR: [GoogleDrive] 1r2XSS-jCDc2jBr1A2-8RXN618wgtFsb7: Unable to download JSON metadata: HTTP Error 429: Too Many Requests",
        "https://drive.google.com/file/d/1r2XSS-jCDc2jBr1A2-8RXN618wgtFsb7/view",
    )
    assert err.code == "drive_rate_limited"
    assert "429" in err.reason
    assert "MAX_FAILURE" not in err.reason


def test_youtube_block_tells_max_to_use_drive():
    err = classify_download_error("Sign in to confirm you're not a bot", "https://www.youtube.com/watch?v=abc")
    assert err.code == "youtube_blocked"
    assert "Drive" in err.hint


def test_scrub_never_leaves_secret_values(monkeypatch):
    monkeypatch.setenv("GOOGLE_DRIVE_API_KEY", "super-secret-drive-key-value")
    text = scrub("failed with key super-secret-drive-key-value")
    assert "super-secret-drive-key-value" not in text
    assert "GOOGLE_DRIVE_API_KEY" in text


def test_retry_helper_retries_429(monkeypatch, tmp_path):
    from runner import download

    calls = {"n": 0}

    class FakeResp:
        status = 200
        headers = {"Content-Type": "video/mp4"}

        def read(self, n=-1):
            if n == 64:
                return b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 48
            return b""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=0):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", hdrs={"Retry-After": "0"}, fp=io.BytesIO(b"slow down"))
        return FakeResp()

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download, "_sleep_backoff", lambda *a, **k: None)
    dest = tmp_path / "out.mp4"
    download._request("https://example.com/video.mp4", {"User-Agent": "test"}, dest=str(dest), timeout=5)
    assert calls["n"] == 3
    assert dest.exists()
