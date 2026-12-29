"""Upload finished clips and caption packs to a Drive folder when credentials exist."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

from runner.download import drive_auth_headers
from runner.errors import ClipError, scrub


def upload_artifacts(folder_id: str, artifacts_dir: str) -> list[dict]:
    if not folder_id:
        return []
    headers = drive_auth_headers()
    if "Authorization" not in headers:
        raise ClipError(
            "drive_folder_id was set but no Drive credentials are available.",
            "Add the GOOGLE_DRIVE_SERVICE_ACCOUNT secret and share the folder with that service account.",
            "drive_auth",
        )
    uploaded = []
    for name in sorted(os.listdir(artifacts_dir)):
        path = os.path.join(artifacts_dir, name)
        if not os.path.isfile(path):
            continue
        if name in ("failure.json",):
            continue
        uploaded.append(_upload_one(folder_id, path, name, headers["Authorization"]))
    return uploaded


def _upload_one(folder_id: str, path: str, name: str, authorization: str) -> dict:
    mime = "video/mp4" if name.endswith(".mp4") else "application/json" if name.endswith(".json") else "text/markdown"
    metadata = json.dumps({"name": name, "parents": [folder_id]}).encode()
    with open(path, "rb") as fh:
        media = fh.read()
    boundary = "openshorts_boundary"
    body = (
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode()
        + metadata
        + f"\r\n--{boundary}\r\nContent-Type: {mime}\r\n\r\n".encode()
        + media
        + f"\r\n--{boundary}--\r\n".encode()
    )
    url = "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&supportsAllDrives=true"
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={
            "Authorization": authorization,
            "Content-Type": f"multipart/related; boundary={boundary}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            info = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise ClipError(
            f"Drive upload failed for {name} (HTTP {e.code}).",
            "Share the destination folder with the service account as Editor.",
            "drive_upload_failed",
        ) from None
    except Exception as e:
        raise ClipError(f"Drive upload failed for {name}: {scrub(str(e))}", code="drive_upload_failed")
    file_id = info.get("id")
    link = f"https://drive.google.com/file/d/{file_id}/view" if file_id else ""
    print(f"Uploaded {name} to Drive.", flush=True)
    return {"name": name, "id": file_id, "link": link}
