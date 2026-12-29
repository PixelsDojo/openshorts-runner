"""Pause trim, 9:16 reframe, and caption burn for short campaign sources."""
from __future__ import annotations

import os
import re
import subprocess

from runner.download import probe_duration
from runner.errors import ClipError, scrub


def _run(cmd, timeout=600):
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise ClipError(
            "ffmpeg failed while preparing the clip.",
            scrub((proc.stderr or b"").decode("utf-8", "ignore")[-300:]),
            "ffmpeg_failed",
        )
    return proc


def detect_edge_silence(path: str, noise_db: float = -30.0, min_silence: float = 0.35):
    """Return (lead_trim, trail_trim) seconds of leading/trailing silence."""
    duration = probe_duration(path)
    proc = subprocess.run(
        ["ffmpeg", "-i", path, "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
         "-f", "null", "-"],
        capture_output=True, timeout=120,
    )
    log = (proc.stderr or b"").decode("utf-8", "ignore")
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", log)]
    lead = 0.0
    trail = duration
    if starts and starts[0] <= 0.05 and ends:
        lead = min(ends[0], max(0.0, duration - 1.0))
    if starts and duration and starts[-1] >= max(0.0, duration - 8) and (not ends or ends[-1] >= duration - 0.15 or len(ends) < len(starts)):
        trail = starts[-1]
    if trail <= lead + 0.8:
        return 0.0, duration
    # Keep a short pad so the first word is not clipped.
    lead = max(0.0, lead - 0.08)
    trail = min(duration, trail + 0.08) if duration else trail
    return lead, trail


def trim_pauses(src: str, dest: str) -> str:
    duration = probe_duration(src)
    lead, trail = detect_edge_silence(src)
    if lead <= 0.05 and (not duration or trail >= duration - 0.05):
        if src != dest:
            _run(["ffmpeg", "-y", "-i", src, "-c", "copy", dest])
        return dest if src != dest else src
    _run(["ffmpeg", "-y", "-ss", f"{lead:.3f}", "-to", f"{trail:.3f}", "-i", src,
          "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", dest])
    return dest


def probe_size(path: str) -> tuple[int, int]:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
        capture_output=True, timeout=30,
    )
    text = (proc.stdout or b"").decode().strip()
    try:
        w, h = text.split(",")[:2]
        return int(w), int(h)
    except Exception:
        return 0, 0


def reframe_vertical(src: str, dest: str, layout: str = "auto") -> str:
    w, h = probe_size(src)
    already = w and h and abs((w / h) - (9 / 16)) < 0.03
    if already and w >= 720:
        _run(["ffmpeg", "-y", "-i", src, "-vf", "scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2",
              "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-movflags", "+faststart", dest])
        return dest
    if (layout or "").lower() == "blur" or (w and h and w > h):
        # Keep the landscape picture whole over a blurred 9:16 background.
        vf = (
            "split[bg][fg];"
            "[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=20[bg];"
            "[fg]scale=1080:-2[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2"
        )
        if (layout or "").lower() != "blur" and w and h and w > h:
            # Default short-source crop: centre 9:16 so faces/products fill the frame.
            vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
    else:
        vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
    _run(["ffmpeg", "-y", "-i", src, "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
          "-c:a", "aac", "-movflags", "+faststart", dest])
    return dest


def transcribe(path: str) -> dict:
    """Transcribe for captions. A Whisper failure must not drop the clip."""
    empty = {"language": "none", "segments": []}
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("Whisper is not installed; shipping the short clip without burned captions.", flush=True)
        return empty
    try:
        model_name = os.environ.get("WHISPER_MODEL", "base")
        device = os.environ.get("WHISPER_DEVICE", "cpu")
        compute = os.environ.get("WHISPER_COMPUTE", "int8")
        model = WhisperModel(model_name, device=device, compute_type=compute)
        segments, info = model.transcribe(path, word_timestamps=True)
        out = {"language": getattr(info, "language", "en") or "en", "segments": []}
        for seg in segments:
            words = []
            for w in (seg.words or []):
                words.append({"word": w.word, "start": w.start, "end": w.end})
            out["segments"].append({
                "start": seg.start, "end": seg.end, "text": seg.text, "words": words,
            })
        return out
    except Exception as e:
        print(f"Whisper captioning skipped ({type(e).__name__}: {e}).", flush=True)
        return empty


def _ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def write_ass(transcript: dict, dest: str, style: str = "default") -> str:
    font = "Fredoka SemiBold" if style == "toy" else "Liberation Sans"
    primary = "&H00F0F0F0"
    highlight = "&H00B469FF" if style == "toy" else "&H0000FFFF"
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},64,{primary},{highlight},&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,4,0,2,60,60,220,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for seg in transcript.get("segments") or []:
        text = (seg.get("text") or "").strip().replace("\n", " ")
        if not text:
            continue
        start = _ass_timestamp(seg.get("start") or 0)
        end = _ass_timestamp(seg.get("end") or 0)
        safe = text.replace("{", "").replace("}", "")
        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{safe}\n")
    with open(dest, "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    return dest


def burn_captions(src: str, dest: str, transcript: dict, style: str = "default") -> str:
    if not (transcript.get("segments") or []):
        _run(["ffmpeg", "-y", "-i", src, "-c", "copy", dest])
        return dest
    ass_path = dest + ".ass"
    write_ass(transcript, ass_path, style=style)
    # Escape for ffmpeg filter.
    ass_escaped = ass_path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    _run(["ffmpeg", "-y", "-i", src, "-vf", f"ass={ass_escaped}",
          "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-movflags", "+faststart", dest])
    return dest


def source_already_captioned(path: str) -> bool:
    """Skip a second caption layer when the campaign asset already has burned-in text."""
    import shutil
    if not shutil.which("tesseract"):
        try:
            import burned_subtitles
            return bool(burned_subtitles.already_captioned(path))
        except Exception:
            return False
    duration = probe_duration(path) or 0
    if duration <= 0:
        return False
    hits = 0
    samples = 8
    for i in range(samples):
        ts = duration * (i + 0.5) / samples
        frame = path + f".ocr{i}.png"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", path, "-frames:v", "1",
                 "-vf", "crop=iw:ih*0.45:0:ih*0.50", frame],
                capture_output=True, timeout=30,
            )
            proc = subprocess.run(
                ["tesseract", frame, "stdout", "--psm", "6"],
                capture_output=True, timeout=20,
            )
            words = [w for w in (proc.stdout or b"").decode("utf-8", "ignore").split() if len(w) > 2]
            if len(words) >= 2:
                hits += 1
        except Exception:
            pass
        finally:
            if os.path.exists(frame):
                os.remove(frame)
    found = hits >= 3
    print(f"Source caption check: {hits}/{samples} frames with text; "
          f"{'skipping extra captions' if found else 'burning captions'}.", flush=True)
    return found


def render_short_source(src: str, workdir: str, layout: str = "auto", style: str = "default") -> tuple[str, dict]:
    os.makedirs(workdir, exist_ok=True)
    trimmed = os.path.join(workdir, "trimmed.mp4")
    framed = os.path.join(workdir, "framed.mp4")
    final = os.path.join(workdir, "clip1.mp4")
    trim_pauses(src, trimmed)
    reframe_vertical(trimmed, framed, layout=layout)
    transcript = transcribe(framed)
    if source_already_captioned(framed):
        _run(["ffmpeg", "-y", "-i", framed, "-c", "copy", final])
    else:
        burn_captions(framed, final, transcript, style=style)
    return final, transcript
