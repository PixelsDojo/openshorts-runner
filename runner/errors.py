"""Clear, Max-friendly failure reasons. Never include secret values."""
from __future__ import annotations

import json
import os
import re

SECRET_ENV_NAMES = (
    "NVIDIA_API_KEY",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_DRIVE_SERVICE_ACCOUNT",
    "GOOGLE_DRIVE_ACCESS_TOKEN",
    "GOOGLE_DRIVE_API_KEY",
    "YOUTUBE_COOKIES",
    "YOUTUBE_COOKIES_FILE",
    "GH_TOKEN",
    "GITHUB_TOKEN",
)


class ClipError(Exception):
    """A pipeline failure with a short reason Max can relay."""

    def __init__(self, reason: str, hint: str = "", code: str = "clip_failed"):
        super().__init__(reason)
        self.reason = reason.strip()
        self.hint = hint.strip()
        self.code = code

    def as_dict(self):
        out = {"ok": False, "code": self.code, "reason": self.reason}
        if self.hint:
            out["hint"] = self.hint
        return out

    def max_line(self) -> str:
        line = f"MAX_FAILURE: {self.reason}"
        if self.hint:
            line += f" | {self.hint}"
        return line


def scrub(text: str) -> str:
    """Drop secret values and cookie file contents from a message."""
    if not text:
        return ""
    cleaned = str(text)
    for name in SECRET_ENV_NAMES:
        value = os.environ.get(name) or ""
        if value and len(value) >= 8:
            cleaned = cleaned.replace(value, f"[{name}]")
    cleaned = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1[token]", cleaned)
    cleaned = re.sub(r"(ya29\.)[A-Za-z0-9._\-]+", r"\1[token]", cleaned)
    return cleaned


def classify_download_error(message: str, url: str = "") -> ClipError:
    text = scrub(message or "")
    low = text.lower()
    host = (url or "").lower()
    if "429" in text or "too many requests" in low:
        return ClipError(
            "Google Drive rate-limited the download (HTTP 429).",
            "Wait a few minutes and retry. If this keeps happening, share the file with the Drive service account and set GOOGLE_DRIVE_SERVICE_ACCOUNT.",
            "drive_rate_limited",
        )
    if "sign in to confirm" in low or "not a bot" in low or "confirm you're not a bot" in low:
        return ClipError(
            "YouTube blocked this GitHub runner as a bot.",
            "Upload the video to Google Drive or a direct mp4 URL and rerun with that link. Optional: add the YOUTUBE_COOKIES secret.",
            "youtube_blocked",
        )
    if "youtube" in low and ("blocked" in low or "http error 403" in low or "unable to download" in low):
        return ClipError(
            "YouTube blocked the download from this cloud runner.",
            "Upload the video to Google Drive or a direct mp4 URL and rerun with that link. Optional: add the YOUTUBE_COOKIES secret.",
            "youtube_blocked",
        )
    if "403" in text and ("drive.google" in host or "google drive" in low or "googledrive" in low):
        return ClipError(
            "Google Drive refused the download (HTTP 403).",
            "Share the file as anyone-with-the-link, or share it with the Drive service account. A private file cannot be fetched anonymously.",
            "drive_forbidden",
        )
    if "html" in low and "drive" in low:
        return ClipError(
            "Google Drive returned a web page instead of the video file.",
            "Share the file with the Drive service account, or use a direct download link.",
            "drive_html",
        )
    return ClipError(
        text[:400] or "Download failed.",
        "Check the link, sharing, and start/end times, then retry.",
        "download_failed",
    )


def write_failure(artifacts_dir: str, err: ClipError) -> None:
    os.makedirs(artifacts_dir, exist_ok=True)
    path = os.path.join(artifacts_dir, "failure.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(err.as_dict(), fh, indent=2)
    print(err.max_line(), flush=True)
