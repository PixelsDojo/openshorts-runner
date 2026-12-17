"""Find subtitles already burned into the source, so ours do not stack on them.

A TV show re-upload came with its own subtitles burned into the bottom of the
picture. The pipeline then burned its own captions as well, and every clip
carried two layers of text: ours just above the source's, the source's cut off
at both sides wherever the 9:16 crop was narrower than the line.

The fix keeps one layer, ours, by trimming the source's subtitle band off the
bottom of every cut clip before it is reframed (``crop_filter``). Cropping from
the bottom keeps the top-left origin, so every face box and crop position the
reframer computes is unchanged; only the height shrinks.

The question goes to Gemini on the same 12 stills at 1024px the layout picker
uses, asked once per source video. It is a separate call on purpose: the layout
prompt's accuracy was measured as is, and a second question in its schema
would change what was measured. Per frame, the model gives the top of the
subtitle text or null; the decision (present in at least half the frames) and
the band (the highest line seen, plus a margin) are made here. The band is a
position, not a routing decision: off by a few percent it trims a sliver more or
less, it never changes a layout.

Off with ``SUBTITLE_BAND_CHECK=0``. Any failure means "no subtitles": the clip
renders exactly as it did before this module existed.
"""
import json
import os

ENABLED = os.environ.get("SUBTITLE_BAND_CHECK", "1").strip() != "0"

# Subtitles must be in at least this share of the readable frames. Lines come
# and go with speech, so a real subtitled video still has frames without text:
# a subtitled TV show showed them in 6 of 12 stills, twice; an unsubtitled
# podcast and a news interview with a ticker checked alongside, in 0 of 12.
MIN_PRESENCE = 0.4

# Never trim more than the bottom quarter. A band reported higher than this is
# not a subtitle track (a lower-third, a caption card, a misread) and trimming
# that much would cost a real part of the picture.
HIGHEST_BAND = 0.75

# Below this the band is a sliver not worth a re-encode.
LOWEST_BAND = 0.97

# Head-room above the highest line seen: descenders of the line above, a box
# behind the text, a frame the model read a little low.
MARGIN = 0.02

PROMPT = """
Each image is a frame sampled from the same landscape video, in order.

For EVERY image, look only for SUBTITLES burned into the picture: lines of
dialogue text, usually centred near the bottom, that transcribe or translate
what is being said. Return its number and subtitle_top: the vertical position
of the TOP of the highest subtitle line, as a fraction of the image height
(0 = top edge, 1 = bottom edge), or null when the frame has no subtitle text.

NOT subtitles (answer null): channel logos, watermarks, news tickers and
crawls, name lower-thirds, score bugs, titles, on-screen graphics, text that is
part of the scene (signs, slides, screens, product labels).
"""


def band_top(answers):
    """Where to cut, as a fraction of the height, from per-frame answers.

    ``answers`` is a list of ``subtitle_top`` values (float or None), one per
    readable frame. Returns None when there is no subtitle track to remove.
    """
    if not answers:
        return None
    tops = []
    for value in answers:
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if 0.0 < v < 1.0:
            tops.append(v)
    if len(tops) < MIN_PRESENCE * len(answers):
        return None
    tops.sort()
    # The highest line seen, ignoring one stray reading: two-line subtitles
    # set the band, a single frame misread as half-way up does not.
    top = tops[1] if len(tops) >= 4 else tops[0]
    cut = top - MARGIN
    if cut < HIGHEST_BAND or cut > LOWEST_BAND:
        return None
    return round(cut, 3)


def crop_filter(band):
    """ffmpeg filter keeping the picture above ``band``, with an even height."""
    return f"crop=iw:trunc(ih*{float(band):.4f}/2)*2:0:0"


def detect(video_path, frames=None):
    """Top of the source's burned-in subtitle band (0..1), or None.

    Never raises: like the layout picker, a missing answer degrades to today's
    render.
    """
    if not ENABLED:
        return None
    api_key = os.getenv("GEMINI_API_KEY")
    import llm_backend
    use_chain = llm_backend.vision_active()
    if not api_key and not use_chain:
        return None
    model_name = os.environ.get("GEMINI_MODEL") or 'gemini-3.1-flash-lite'
    try:
        from pydantic import BaseModel

        import gemini_worker
        import layout_picker

        class FrameSubtitle(BaseModel):
            frame: int
            subtitle_top: float | None

        class SubtitleAnswer(BaseModel):
            frames: list[FrameSubtitle]

        frames = frames if frames is not None else layout_picker.sample_frames(video_path)
        if not frames:
            return None
        if use_chain:
            # NVIDIA vision, Groq vision as fallback (15-dec-2026).
            answer = llm_backend.generate_vision_json(PROMPT, frames, SubtitleAnswer) or {}
        else:
            from google import genai
            from google.genai import types as genai_types
            client = genai.Client(api_key=api_key)
            parts = [genai_types.Part.from_bytes(data=b, mime_type="image/jpeg")
                     for b in frames]
            response = client.models.generate_content(
                model=model_name,
                contents=parts + [PROMPT],
                config=genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=SubtitleAnswer,
                ))
            gemini_worker.raise_if_blocked(response)
            answer = json.loads(response.text) or {}
    except Exception as e:
        print(f"   ⚠️ Burned-in subtitle check failed ({e}) — captions as usual.")
        return None

    per_frame = [f.get("subtitle_top") for f in answer.get("frames", [])
                 if isinstance(f, dict)][:len(frames)]
    band = band_top(per_frame)
    seen = sum(1 for v in per_frame if v is not None)
    if band is None:
        print(f"   💬 No burned-in subtitle track ({seen}/{len(per_frame)} frames with text).")
    else:
        print(f"   💬 Source has burned-in subtitles ({seen}/{len(per_frame)} frames) — "
              f"trimming below {band:.0%} so only our captions show.")
    return band


# Vertical sources that are passed through untouched (never cropped) can still
# arrive with captions already burned in, e.g. campaign assets. Cropping them
# would cut the picture, so instead we detect them and skip our caption burn,
# keeping exactly one caption layer (15-dec-2026).
ALREADY_CAPTIONED_ENV = "OPENSHORTS_SOURCE_ALREADY_CAPTIONED"

PRESENCE_PROMPT = """
These images are frames sampled from the same short video, in order.

Count how many frames show burned-in CAPTIONS: text added in editing that
transcribes what a speaker is saying (often white or yellow words, centred,
changing as the speech goes on). Do NOT count logos, watermarks, titles,
game or on-screen graphics, or text that is part of the scene.

Reply with JSON only: {"captioned_frames": <number>, "total": <number of frames>}
"""


# Middle and bottom bands (fractions of the height) where captions sit.
OCR_BANDS = ((0.28, 0.70), (0.55, 0.98))
OCR_MIN_CONF = 55
# Captions count as present from this share of sampled frames (at least 3
# frames). Kept low on purpose: a missed source caption means two stacked
# caption layers, while a false alarm only means our captions are left off.
OCR_MIN_SHARE = 0.15


def _ocr_words(image_path, psm):
    """Confident word boxes read by tesseract: dicts with text, x, y, w, h."""
    import re
    import subprocess
    out = subprocess.run(["tesseract", image_path, "-", "--psm", str(psm), "tsv"],
                         capture_output=True, text=True, timeout=60).stdout
    words = []
    for line in out.splitlines()[1:]:
        p = line.split("	")
        if len(p) < 12:
            continue
        try:
            conf = float(p[10])
        except ValueError:
            continue
        txt = p[11].strip()
        letters = re.sub(r"[^A-Za-z]", "", txt)
        # Any case: campaign captions are often sentence case ("what's his
        # name"), which the old UPPERCASE-only rule missed (17-dec-2026).
        if (conf >= OCR_MIN_CONF and len(letters) >= 2
                and len(letters) >= 0.6 * len(txt)):
            words.append({"t": txt, "x": int(p[6]), "y": int(p[7]),
                          "w": int(p[8]), "h": int(p[9])})
    return words


def _ocr_lines(words):
    """Group word boxes into lines (similar vertical centre and height)."""
    groups = []
    for w in sorted(words, key=lambda w: w["y"] + w["h"] / 2):
        cy = w["y"] + w["h"] / 2
        for g in groups:
            gy = sum(v["y"] + v["h"] / 2 for v in g) / len(g)
            gh = sorted(v["h"] for v in g)[len(g) // 2]
            if abs(cy - gy) < 0.6 * max(gh, w["h"]) and 0.5 <= w["h"] / gh <= 2.0:
                g.append(w)
                break
        else:
            groups.append([w])
    return groups


def _frame_has_caption_line(full, td, W, H):
    """True when a sampled frame shows a line of 2+ words of caption size in
    the middle or bottom band (where burned-in captions sit)."""
    from PIL import Image
    im = Image.open(full)
    band = os.path.join(td, "band.png")
    for a, b in OCR_BANDS:
        im.crop((0, int(H * a), W, int(H * b))).save(band)
        for psm in (11, 6):
            for g in _ocr_lines(_ocr_words(band, psm)):
                if len(g) < 2:
                    continue
                cy = sum(v["y"] + v["h"] / 2 for v in g) / len(g) + H * a
                mh = sorted(v["h"] for v in g)[len(g) // 2]
                if 0.012 * H <= mh <= 0.09 * H and 0.30 <= cy / H <= 0.96:
                    return True
    return False


def _ocr_caption_frames(video_path, n=None):
    """(frames with a caption-like line, frames sampled). None when tesseract
    is unavailable or the video cannot be read."""
    import shutil
    import subprocess
    import tempfile
    if not shutil.which("tesseract"):
        return None
    try:
        dur = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video_path],
            capture_output=True, text=True, timeout=60).stdout.strip())
    except Exception:
        return None
    if not dur > 0:
        return None
    # About one frame every 0.75 s, 12 to 30 frames (was a fixed 12).
    n = n or max(12, min(30, int(dur / 0.75)))
    hits = 0
    done = 0
    with tempfile.TemporaryDirectory() as td:
        full = os.path.join(td, "f.png")
        for i in range(n):
            t = (i + 0.5) * dur / n
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", video_path,
                                "-frames:v", "1", "-vf", "scale=1080:-1", full],
                               capture_output=True, timeout=60)
            if r.returncode != 0 or not os.path.exists(full):
                continue
            try:
                from PIL import Image
                W, H = Image.open(full).size
                done += 1
                if _frame_has_caption_line(full, td, W, H):
                    hits += 1
            finally:
                if os.path.exists(full):
                    os.remove(full)
    if not done:
        return None
    return hits, done


def already_captioned(video_path, frames=None):
    """True when a vertical (pass-through) source already has burned-in captions.

    Uses local OCR (tesseract) on 12-30 sampled frames, in the middle and
    bottom bands: a line of 2+ confident words of caption size, any case. Falls back to the
    vision check only when tesseract is not installed.
    Never raises; any failure means False (captions burn as before).
    Off with SUBTITLE_BAND_CHECK=0.
    """
    if not ENABLED:
        return False
    try:
        res = _ocr_caption_frames(video_path)
        if res is not None:
            hits, n = res
            found = hits >= 3 and hits >= OCR_MIN_SHARE * n
            # Borderline (a few frames with caption-like text): when in doubt,
            # do not burn a second layer.
            doubt = not found and hits >= 2 and hits >= 0.08 * n
            found = found or doubt
            print(f"   💬 source captions detected: {'yes' if found else 'no'}, "
                  f"{hits}/{n} frames with caption text"
                  f"{' (borderline, treated as yes)' if doubt else ''} — "
                  f"{'skipping our caption burn' if found else 'captions as usual'}.")
            return found
        print("   ⚠️ tesseract not installed — falling back to the vision check.")
        return _already_captioned_vision(video_path, frames)
    except Exception as e:
        print(f"   ⚠️ Already-captioned check failed ({e}) — captions as usual.")
        return False


def _already_captioned_vision(video_path, frames=None):
    try:
        import llm_backend
        if not llm_backend.vision_active():
            return False
        import layout_picker
        frames = list(frames if frames is not None else layout_picker.sample_frames(video_path))
        if not frames:
            return False
        # At most 3 frames: the Groq vision fallback accepts only 3 images.
        idx = sorted({len(frames) // 4, len(frames) // 2, (3 * len(frames)) // 4})
        picks = [frames[i] for i in idx]
        answer = llm_backend.generate_vision_json(PRESENCE_PROMPT, picks) or {}
        n = int(answer.get("captioned_frames") or 0)
        found = n * 2 >= len(picks)
        print(f"   💬 Vertical source already captioned: {'yes' if found else 'no'} "
              f"({n}/{len(picks)} frames) — {'skipping our caption burn' if found else 'captions as usual'}.")
        return found
    except Exception as e:
        print(f"   ⚠️ Already-captioned vision check failed ({e}) — captions as usual.")
        return False
