"""Download campaign sources without yt-dlp's Google Drive extractor.

Drive files use the Drive API (service account, access token, or API key) with
retry/backoff on 429. Direct URLs stream to disk. YouTube uses yt-dlp, with
optional cookies, and fails with a Drive/direct-URL fallback hint.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

from runner.errors import ClipError, classify_download_error, scrub

DRIVE_HOSTS = (
    "drive.google.com",
    "docs.google.com",
    "drive.usercontent.google.com",
)
YOUTUBE_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com", "m.youtube.com")
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 6
USER_AGENT = "Mozilla/5.0 (compatible; OpenShortsRunner/2.0)"


def host_of(url: str) -> str:
    try:
        return (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        return ""


def is_drive_url(url: str) -> bool:
    host = host_of(url)
    return any(host == h or host.endswith("." + h) for h in DRIVE_HOSTS)


def is_youtube_url(url: str) -> bool:
    host = host_of(url)
    return any(host == h or host.endswith("." + h) for h in YOUTUBE_HOSTS)


def parse_drive_id(url: str) -> Optional[str]:
    if not url:
        return None
    parsed = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(parsed.query)
    if qs.get("id"):
        return qs["id"][0]
    path = parsed.path or ""
    m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", path)
    if m:
        return m.group(1)
    m = re.search(r"/d/([a-zA-Z0-9_-]+)", path)
    if m:
        return m.group(1)
    return None


def _sleep_backoff(attempt: int, retry_after: Optional[str] = None) -> None:
    if retry_after:
        try:
            time.sleep(min(60.0, max(1.0, float(retry_after))))
            return
        except ValueError:
            pass
    delay = min(32.0, (2 ** attempt) + random.random())
    time.sleep(delay)


def _looks_like_html(content_type: str, sample: bytes) -> bool:
    ctype = (content_type or "").lower()
    if "text/html" in ctype or "application/json" in ctype:
        return True
    head = sample.lstrip()[:32].lower()
    return head.startswith(b"<!doctype") or head.startswith(b"<html") or head.startswith(b"{")


def _service_account_token() -> Optional[str]:
    raw = (os.environ.get("GOOGLE_DRIVE_SERVICE_ACCOUNT") or "").strip()
    if not raw:
        return None
    try:
        info = json.loads(raw)
    except json.JSONDecodeError:
        raise ClipError(
            "GOOGLE_DRIVE_SERVICE_ACCOUNT is not valid JSON.",
            "Paste the full service-account key JSON into the repo secret. Do not wrap it in extra quotes.",
            "drive_auth",
        )
    try:
        from google.oauth2 import service_account
        from google.auth.transport.requests import Request
    except ImportError:
        raise ClipError(
            "google-auth is missing, so the Drive service account cannot be used.",
            "Rebuild the runner image or pip install google-auth requests.",
            "drive_auth",
        )
    creds = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/drive"]
    )
    creds.refresh(Request())
    return creds.token


def drive_auth_headers() -> dict:
    token = (os.environ.get("GOOGLE_DRIVE_ACCESS_TOKEN") or "").strip() or _service_account_token()
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _api_key() -> str:
    return (os.environ.get("GOOGLE_DRIVE_API_KEY") or "").strip()


def _request(url: str, headers: dict, dest: Optional[str] = None, timeout: int = 120):
    req = urllib.request.Request(url, headers=headers)
    last_err = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if dest is None:
                    return resp.status, dict(resp.headers), resp.read()
                sample = resp.read(64)
                content_type = resp.headers.get("Content-Type", "")
                if _looks_like_html(content_type, sample):
                    raise ClipError(
                        "Google Drive returned a web page instead of the video file.",
                        "Share the file with the Drive service account, or confirm the link is a file, not a folder.",
                        "drive_html",
                    )
                os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
                with open(dest, "wb") as out:
                    out.write(sample)
                    shutil.copyfileobj(resp, out, length=1024 * 1024)
                return resp.status, dict(resp.headers), dest
        except urllib.error.HTTPError as e:
            last_err = e
            body = ""
            try:
                body = e.read(300).decode("utf-8", "ignore")
            except Exception:
                pass
            if e.code in RETRY_STATUSES and attempt < MAX_ATTEMPTS - 1:
                print(f"Drive/HTTP {e.code} on attempt {attempt + 1}; retrying.", flush=True)
                _sleep_backoff(attempt, e.headers.get("Retry-After") if e.headers else None)
                continue
            raise classify_download_error(f"HTTP {e.code} {body}", url) from None
        except ClipError:
            raise
        except Exception as e:
            last_err = e
            if attempt < MAX_ATTEMPTS - 1:
                print(f"Download attempt {attempt + 1} failed ({type(e).__name__}); retrying.", flush=True)
                _sleep_backoff(attempt)
                continue
            raise classify_download_error(scrub(str(e)), url) from None
    raise classify_download_error(scrub(str(last_err)), url)


def download_drive_file(file_id: str, dest: str) -> str:
    headers = drive_auth_headers()
    key = _api_key()
    authed = "Authorization" in headers
    if not authed and not key:
        # Last resort: public confirm download. Often returns HTML for cloud IPs.
        return _download_drive_public(file_id, dest)

    meta_url = (
        f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}"
        f"?fields=id,name,mimeType,size,shortcutDetails&supportsAllDrives=true"
    )
    media_url = (
        f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}"
        f"?alt=media&supportsAllDrives=true"
    )
    if key and not authed:
        meta_url += f"&key={urllib.parse.quote(key)}"
        media_url += f"&key={urllib.parse.quote(key)}"

    try:
        _status, _hdrs, raw = _request(meta_url, headers, dest=None, timeout=60)
        meta = json.loads(raw.decode("utf-8"))
    except ClipError:
        if not authed:
            return _download_drive_public(file_id, dest)
        raise
    mime = str(meta.get("mimeType") or "")
    if mime == "application/vnd.google-apps.folder":
        raise ClipError(
            "That Google Drive link is a folder, not a video file.",
            "Open the folder, copy the video file link, and rerun.",
            "drive_folder",
        )
    if mime.startswith("application/vnd.google-apps."):
        raise ClipError(
            "That Google Drive link is a Google Doc, not a video.",
            "Pass the campaign mp4/mov file link.",
            "drive_not_video",
        )
    size = int(meta.get("size") or 0)
    if size >= 2 * 1024 * 1024 * 1024 and not (
        os.environ.get("START_TIME") or os.environ.get("END_TIME")
    ):
        raise ClipError(
            f"This Drive file is {size / (1024 ** 3):.1f} GB, large enough to stall the runner.",
            "Set start_time and end_time to a 5-10 minute slice of the livestream, then rerun.",
            "source_too_large",
        )
    name = meta.get("name") or file_id
    print(f"Downloading Drive file {name} via Drive API ({'auth' if authed else 'api-key'}).", flush=True)
    _request(media_url, headers, dest=dest, timeout=600)
    if not os.path.exists(dest) or os.path.getsize(dest) < 32:
        raise ClipError("Drive download finished but the file is empty.", code="drive_empty")
    return dest


def _download_drive_public(file_id: str, dest: str) -> str:
    url = f"https://drive.google.com/uc?export=download&id={urllib.parse.quote(file_id)}&confirm=t"
    print("No Drive credentials set; trying a public Drive download with retries.", flush=True)
    try:
        _request(url, {"User-Agent": USER_AGENT}, dest=dest, timeout=600)
        return dest
    except ClipError as e:
        raise ClipError(
            e.reason,
            "Add GOOGLE_DRIVE_SERVICE_ACCOUNT (share the file with that account) or GOOGLE_DRIVE_API_KEY for anyone-with-the-link files.",
            e.code,
        )


def download_direct(url: str, dest: str) -> str:
    print("Downloading direct URL.", flush=True)
    _request(url, {"User-Agent": USER_AGENT}, dest=dest, timeout=600)
    if not os.path.exists(dest) or os.path.getsize(dest) < 32:
        raise ClipError("Direct download finished but the file is empty.", code="download_empty")
    with open(dest, "rb") as fh:
        sample = fh.read(64)
    if _looks_like_html("", sample):
        raise ClipError(
            "The URL returned a web page instead of a video file.",
            "Use a direct mp4/mov link, or a Google Drive file link.",
            "not_video",
        )
    return dest


def _cookies_file() -> Optional[str]:
    path = (os.environ.get("YOUTUBE_COOKIES_FILE") or "").strip()
    if path and os.path.exists(path):
        return path
    raw = os.environ.get("YOUTUBE_COOKIES") or ""
    if not raw.strip():
        return None
    dest = os.path.join(os.environ.get("RUNNER_TEMP") or "/tmp", "youtube_cookies.txt")
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(raw)
    os.chmod(dest, 0o600)
    return dest


def download_youtube(url: str, dest: str) -> str:
    try:
        import yt_dlp
    except ImportError:
        raise ClipError(
            "yt-dlp is not installed, so YouTube links cannot be downloaded.",
            "Upload the video to Google Drive or a direct mp4 URL and rerun.",
            "youtube_tooling",
        )
    cookies = _cookies_file()
    outtmpl = dest
    if dest.endswith(".mp4"):
        outtmpl = dest[:-4] + ".%(ext)s"
    opts = {
        "outtmpl": outtmpl,
        "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
        "merge_output_format": "mp4",
        "quiet": True,
        "noprogress": True,
        "retries": 3,
        "fragment_retries": 3,
    }
    if cookies:
        opts["cookiefile"] = cookies
        print("Using YouTube cookies from the repo secret.", flush=True)
    else:
        print("No YOUTUBE_COOKIES secret; trying YouTube anonymously.", flush=True)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as e:
        raise classify_download_error(scrub(str(e)), url)
    # yt-dlp may write dest or dest with another extension.
    if os.path.exists(dest) and os.path.getsize(dest) > 32:
        return dest
    stem = dest[:-4] if dest.endswith(".mp4") else dest
    for ext in (".mp4", ".mkv", ".webm"):
        candidate = stem + ext
        if os.path.exists(candidate) and os.path.getsize(candidate) > 32:
            if candidate != dest:
                os.replace(candidate, dest)
            return dest
    raise ClipError(
        "YouTube download finished but no video file was written.",
        "Upload the video to Google Drive or a direct mp4 URL and rerun.",
        "youtube_blocked",
    )


def download_source(url: str, dest: str) -> str:
    if not url or not url.startswith(("http://", "https://")):
        raise ClipError("video_url must be an http(s) link.", code="bad_input")
    if is_drive_url(url):
        file_id = parse_drive_id(url)
        if not file_id:
            raise ClipError(
                "Could not read a Google Drive file id from that link.",
                "Use a file link like https://drive.google.com/file/d/FILE_ID/view",
                "bad_input",
            )
        return download_drive_file(file_id, dest)
    if is_youtube_url(url):
        return download_youtube(url, dest)
    return download_direct(url, dest)


def probe_duration(path: str) -> float:
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            capture_output=True, timeout=30, check=False,
        )
        return float((proc.stdout or b"").decode().strip() or 0)
    except Exception:
        return 0.0


def slice_media(src: str, dest: str, start: Optional[float], end: Optional[float]) -> str:
    if start in (None, 0, 0.0) and end in (None, ""):
        if src != dest:
            shutil.copyfile(src, dest)
        return dest
    duration = probe_duration(src)
    ss = max(0.0, float(start or 0))
    to = float(end) if end not in (None, "") else duration
    if duration and to > duration:
        to = duration
    if to - ss < 1:
        raise ClipError(
            "start_time/end_time must cover at least 1 second of video.",
            "For a livestream, pick a 5-10 minute slice.",
            "bad_input",
        )
    cmd = ["ffmpeg", "-y", "-ss", f"{ss:.3f}", "-to", f"{to:.3f}", "-i", src,
           "-c", "copy", dest]
    proc = subprocess.run(cmd, capture_output=True, timeout=600)
    if proc.returncode != 0 or not os.path.exists(dest) or os.path.getsize(dest) < 32:
        # Stream copy can fail on some keyframe layouts; re-encode the slice.
        cmd = ["ffmpeg", "-y", "-ss", f"{ss:.3f}", "-to", f"{to:.3f}", "-i", src,
               "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", dest]
        proc = subprocess.run(cmd, capture_output=True, timeout=900)
        if proc.returncode != 0:
            raise ClipError(
                "Could not cut the requested start/end slice.",
                scrub((proc.stderr or b"").decode("utf-8", "ignore")[-300:]),
                "slice_failed",
            )
    return dest
