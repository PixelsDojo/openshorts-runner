"""Run the clipping pipeline inside GitHub Actions and collect clips + caption packs.

Downloads the source first (Drive API, direct URL, or YouTube), slices huge
livestreams when start/end are set, uses short-source mode under 45s, then
either renders that short asset or submits the file to the local OpenShorts API.
Failures write artifacts/failure.json and a MAX_FAILURE line Max can relay.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

from runner.campaign import (
    api_clip_band,
    campaign_rules_text,
    filter_excluded_clips,
    is_short_source,
    length_band,
    parse_exclude_timestamps,
    parse_hms,
    plan_short_window,
    wants_no_split,
    wants_product_first,
)
from runner.captions import build_pack, write_packs
from runner.download import download_source, probe_duration, slice_media
from runner.drive_upload import upload_artifacts
from runner.errors import ClipError, classify_download_error, scrub, write_failure
from runner.media import render_short_source

URL = os.environ.get("VIDEO_URL") or ""
N = int(os.environ.get("NUM_CLIPS") or 3)
NOTE = os.environ.get("NOTE", "")
BASE = "http://127.0.0.1:8000"
OUT = "artifacts"
os.makedirs(OUT, exist_ok=True)


def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as f:
            return f.status, json.loads(f.read() or b"{}")
    except urllib.error.HTTPError as e:
        detail = e.read().decode()[:800]
        try:
            parsed = json.loads(detail)
        except Exception:
            parsed = {"error": detail}
        return e.code, parsed


def fail(err: ClipError, code: int = 1):
    write_failure(OUT, err)
    sys.exit(code)


def prepare_source() -> str:
    os.makedirs("src_in", exist_ok=True)
    src = os.environ.get("SOURCE_FILE")
    if src and os.path.exists(src):
        local = src
    else:
        if not URL:
            raise ClipError("video_url is required unless a pre-downloaded source_tag is set.", code="bad_input")
        local = os.path.join("src_in", "source.mp4")
        download_source(URL, local)
    start = parse_hms(os.environ.get("START_TIME"))
    end = parse_hms(os.environ.get("END_TIME"))
    if start is not None or end is not None:
        sliced = os.path.join("src_in", "sliced.mp4")
        local = slice_media(local, sliced, start, end)
    size = os.path.getsize(local)
    if size >= 2 * 1024 * 1024 * 1024 and start is None and end is None:
        raise ClipError(
            f"This source is {size / (1024 ** 3):.1f} GB, large enough to stall the runner.",
            "Set start_time and end_time to a 5-10 minute slice, then rerun.",
            "source_too_large",
        )
    return local


def run_short_source(src: str, min_length, max_length, rules: str):
    duration = probe_duration(src)
    prefer_start = wants_product_first(rules) or True
    start, end = plan_short_window(duration, min_length, max_length, prefer_start=prefer_start)
    windowed = src
    if start > 0.05 or (duration and end < duration - 0.05):
        windowed = os.path.join("src_in", "short_window.mp4")
        slice_media(src, windowed, start, end)
    layout = os.environ.get("OPENSHORTS_LAYOUT", "auto")
    style = os.environ.get("OPENSHORTS_STYLE", "default")
    clip_path, transcript = render_short_source(windowed, "short_work", layout=layout, style=style)
    shutil.copy(clip_path, os.path.join(OUT, "clip1.mp4"))
    clip_dur = probe_duration(clip_path)
    summary = {
        "source_url": URL,
        "note": NOTE,
        "mode": "short_source",
        "requested_clips": 1,
        "seconds": None,
        "clips": [{
            "file": "clip1.mp4",
            "title": ((transcript.get("segments") or [{}])[0].get("text") or NOTE or "Short source clip").strip()[:100],
            "start": 0,
            "end": round(clip_dur, 3),
            "score": None,
        }],
    }
    return summary, transcript


def run_full_pipeline(src: str, min_length, max_length, exclude_ranges, rules: str):
    log = open("server.log", "w")
    env = os.environ.copy()
    env["MIN_SOURCE_SECONDS"] = "0"
    env["QUALITY_GATE_MIN_HEIGHT"] = "0"
    env["CAMPAIGN_RULES"] = rules
    env["EXCLUDE_TIMESTAMPS"] = os.environ.get("EXCLUDE_TIMESTAMPS", "")
    if wants_no_split(rules, os.environ.get("OPENSHORTS_LAYOUT", "")):
        env["SPLIT_LAYOUT"] = "0"
        env["OPENSHORTS_LAYOUT"] = env.get("OPENSHORTS_LAYOUT") or "auto"
    srv = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    )
    try:
        for _ in range(120):
            try:
                if urllib.request.urlopen(BASE + "/health/ready", timeout=3).status == 200:
                    break
            except Exception:
                time.sleep(2)
        else:
            raise ClipError("The clip server did not start.", "Check server.log in the artifacts.", "server_start")
        t0 = time.time()
        body = {
            "acknowledged": True,
            "target_clips": N,
            "output_format": "vertical",
            "force_low_quality": True,
        }
        api_min, api_max = api_clip_band(min_length, max_length)
        if api_min is not None:
            body["clip_min_seconds"] = api_min
        if api_max is not None:
            body["clip_max_seconds"] = api_max
        st, up = req("POST", "/api/uploads", {"filename": os.path.basename(src)})
        if st >= 400:
            raise ClipError(f"Upload slot failed ({st}): {scrub(str(up))}", code="upload_failed")
        with open(src, "rb") as fh:
            ur = urllib.request.Request(
                BASE + "/api/uploads/" + up["upload_id"], data=fh, method="PUT",
                headers={"Content-Length": str(os.path.getsize(src))},
            )
            urllib.request.urlopen(ur, timeout=600).read()
        body["upload_id"] = up["upload_id"]
        st, p = req("POST", "/api/process", body)
        if st >= 400:
            detail = p.get("detail") if isinstance(p, dict) else p
            raise ClipError(f"Clip job was rejected: {scrub(str(detail))}", code="submit_failed")
        job = p["job_id"]
        print("job", job, flush=True)
        seen = 0
        status = {}
        while True:
            st, status = req("GET", f"/api/status/{job}")
            logs = status.get("logs") or []
            for line in logs[seen:]:
                print("  ", str(line)[:200], flush=True)
            seen = len(logs)
            if status.get("status") in ("completed", "failed"):
                break
            if time.time() - t0 > 50 * 60:
                raise ClipError("Clip job timed out after 50 min.", code="timeout")
            time.sleep(10)
        if status.get("status") != "completed":
            logs = status.get("logs") or []
            reason = next((ln for ln in reversed(logs) if ln), "Clip job failed.")
            raise classify_download_error(reason, URL) if "download" in reason.lower() or "youtube" in reason.lower() or "429" in reason else ClipError(
                scrub(str(reason))[:400],
                "See server.log in the artifacts for the full reason.",
                "job_failed",
            )
        clips = (status.get("result") or {}).get("clips") or []
        clips = filter_excluded_clips(clips, exclude_ranges, min_length)
        jobdir = os.path.join("output", job)
        copied = []
        kept = []
        for i, c in enumerate(clips):
            rel = (c.get("video_url") or "").split("?")[0]
            fn = os.path.basename(rel)
            src_clip = os.path.join(jobdir, fn)
            if fn and os.path.exists(src_clip):
                out_name = f"clip{len(kept)+1}.mp4"
                shutil.copy(src_clip, os.path.join(OUT, out_name))
                copied.append(out_name)
                kept.append({
                    "file": out_name,
                    "title": c.get("video_title_for_youtube_short"),
                    "start": c.get("start"),
                    "end": c.get("end"),
                    "score": c.get("predicted_score"),
                    "raw": {k: v for k, v in c.items() if k not in ("video_url",)},
                })
        if not kept:
            raise ClipError(
                "No clip files were produced.",
                "If exclude_timestamps removed every moment, clear that input or pick a different slice.",
                "no_clips",
            )
        summary = {
            "source_url": URL,
            "note": NOTE,
            "mode": "full",
            "requested_clips": N,
            "seconds": round(time.time() - t0),
            "clips": kept,
        }
        transcript = None
        return summary, transcript
    finally:
        srv.terminate()
        log.close()


def main():
    try:
        min_length, max_length = length_band(os.environ.get("MIN_LENGTH"), os.environ.get("MAX_LENGTH"))
        exclude_ranges = parse_exclude_timestamps(os.environ.get("EXCLUDE_TIMESTAMPS"))
        rules = campaign_rules_text(NOTE, os.environ.get("CAMPAIGN_RULES", ""))
        src = prepare_source()
        duration = probe_duration(src)
        print(f"Source duration: {duration:.2f}s", flush=True)
        short_mode = (os.environ.get("SHORT_SOURCE_MODE") or "auto").strip().lower()
        use_short = short_mode == "on" or (short_mode != "off" and is_short_source(duration, max_length))
        t0 = time.time()
        if use_short:
            print("Short-source mode: reframe, trim pauses, captions.", flush=True)
            summary, transcript = run_short_source(src, min_length, max_length, rules)
        else:
            summary, transcript = run_full_pipeline(src, min_length, max_length, exclude_ranges, rules)
        summary["seconds"] = round(time.time() - t0)
        json.dump(summary, open(os.path.join(OUT, "clips.json"), "w"), indent=2, default=str)
        pack = build_pack(summary["clips"], note=NOTE, rules=rules, transcript=transcript)
        write_packs(OUT, pack)
        folder = (os.environ.get("DRIVE_FOLDER_ID") or "").strip()
        if folder:
            uploaded = upload_artifacts(folder, OUT)
            json.dump(uploaded, open(os.path.join(OUT, "drive_upload.json"), "w"), indent=2)
        print(f"done: {len(summary['clips'])} clips, {summary['seconds']}s", flush=True)
    except ClipError as e:
        fail(e)
    except Exception as e:
        fail(ClipError(scrub(str(e))[:400], "See server.log and the job logs.", "clip_failed"))


if __name__ == "__main__":
    main()
