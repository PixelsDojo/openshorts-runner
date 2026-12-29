"""Campaign length, exclude windows, and short-source planning."""
from __future__ import annotations

import json
import math
import os
import re
from typing import Iterable

from runner.errors import ClipError

SHORT_SOURCE_SECONDS = 45.0


def _float_or_none(raw):
    if raw in (None, ""):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        raise ClipError(f"Expected a number of seconds, got {raw!r}.", code="bad_input")


def parse_hms(raw) -> float | None:
    """Seconds from '90', '1:30', '01:02:03', or ''."""
    if raw in (None, ""):
        return None
    text = str(raw).strip()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    if not 2 <= len(parts) <= 3:
        raise ClipError(
            f"Time {raw!r} must be seconds or H:MM:SS.",
            "Example: start_time=120 or start_time=0:02:00",
            "bad_input",
        )
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ClipError(f"Time {raw!r} is not a valid timestamp.", code="bad_input")
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    return nums[0] * 3600 + nums[1] * 60 + nums[2]


def parse_exclude_timestamps(raw) -> list[tuple[float, float]]:
    """Parse '12-18,40-45' or JSON [[12,18],[40,45]] into inclusive ranges."""
    if raw in (None, ""):
        return []
    text = str(raw).strip()
    ranges: list[tuple[float, float]] = []
    if text.startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ClipError(f"exclude_timestamps JSON is invalid: {e}", code="bad_input")
        for item in data:
            if isinstance(item, dict):
                start, end = item.get("start"), item.get("end")
            else:
                start, end = item[0], item[1]
            ranges.append(_norm_range(start, end))
        return ranges
    for chunk in re.split(r"[;,]", text):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" not in chunk:
            raise ClipError(
                f"exclude_timestamps entry {chunk!r} must look like start-end.",
                "Example: 12.5-18,40-52",
                "bad_input",
            )
        start_s, end_s = chunk.split("-", 1)
        ranges.append(_norm_range(parse_hms(start_s), parse_hms(end_s)))
    return ranges


def _norm_range(start, end) -> tuple[float, float]:
    try:
        a = float(start)
        b = float(end)
    except (TypeError, ValueError):
        raise ClipError("exclude_timestamps values must be seconds.", code="bad_input")
    if b < a:
        a, b = b, a
    if b - a <= 0:
        raise ClipError("exclude_timestamps ranges must have a positive length.", code="bad_input")
    return (round(a, 3), round(b, 3))


def overlaps(start: float, end: float, ranges: Iterable[tuple[float, float]], pad: float = 0.15) -> bool:
    for a, b in ranges:
        if start < b + pad and end > a - pad:
            return True
    return False


def filter_excluded_clips(clips: list[dict], ranges: list[tuple[float, float]], min_length: float | None):
    """Drop clips that reuse an excluded moment. Shrink a partial overlap when the remainder is long enough."""
    if not ranges:
        return clips
    kept = []
    for clip in clips:
        start = float(clip.get("start") or 0)
        end = float(clip.get("end") or 0)
        if not overlaps(start, end, ranges):
            kept.append(clip)
            continue
        # Try to keep a non-overlapping head or tail.
        candidate = None
        for a, b in ranges:
            if start < b and end > a:
                left = (start, min(end, a))
                right = (max(start, b), end)
                options = [span for span in (left, right) if span[1] - span[0] >= (min_length or 5)]
                if options:
                    candidate = max(options, key=lambda span: span[1] - span[0])
        if candidate:
            updated = dict(clip)
            updated["start"], updated["end"] = round(candidate[0], 3), round(candidate[1], 3)
            if not overlaps(updated["start"], updated["end"], ranges):
                kept.append(updated)
    return kept


def length_band(min_length, max_length) -> tuple[float | None, float | None]:
    lo = _float_or_none(min_length)
    hi = _float_or_none(max_length)
    if lo is not None and lo < 1:
        raise ClipError("min_length must be at least 1 second.", code="bad_input")
    if hi is not None and hi < 1:
        raise ClipError("max_length must be at least 1 second.", code="bad_input")
    if lo is not None and hi is not None and hi < lo:
        raise ClipError("max_length must be greater than or equal to min_length.", code="bad_input")
    return lo, hi


def api_clip_band(min_length, max_length) -> tuple[float | None, float | None]:
    """OpenShorts requires max at least 5s above min. Widen a tight campaign band."""
    lo, hi = length_band(min_length, max_length)
    if lo is None and hi is None:
        return None, None
    if lo is None:
        lo = max(5.0, (hi or 60) - 15)
    if hi is None:
        hi = lo + 15
    if hi < lo + 5:
        hi = lo + 5
    return lo, hi


def is_short_source(duration: float, max_length: float | None = None) -> bool:
    if duration <= 0:
        return False
    if duration < SHORT_SOURCE_SECONDS:
        return True
    if max_length and duration <= max_length + 0.35:
        return True
    return False


def plan_short_window(duration: float, min_length: float | None, max_length: float | None,
                      prefer_start: bool = True) -> tuple[float, float]:
    """Pick the keep-window for a short campaign asset."""
    if duration <= 0:
        raise ClipError("Could not read the source duration.", code="bad_source")
    lo = min_length or 0
    hi = max_length or duration
    if duration + 0.05 < lo:
        raise ClipError(
            f"This source is only {duration:.1f}s, shorter than the campaign minimum of {lo:g}s.",
            "Use a longer asset, or lower min_length if the campaign allows it.",
            "source_too_short",
        )
    if duration <= hi + 0.05:
        return 0.0, round(duration, 3)
    # Longer than max: keep a max-length window. Product-first campaigns keep the opening.
    if prefer_start:
        return 0.0, round(hi, 3)
    start = max(0.0, (duration - hi) / 2.0)
    return round(start, 3), round(start + hi, 3)


def wants_product_first(rules: str) -> bool:
    text = (rules or "").lower()
    return "first 4" in text or "product in the first" in text or "first four" in text


def wants_no_split(rules: str, layout: str = "") -> bool:
    text = (rules or "").lower()
    if (layout or "").lower() == "blur":
        return True
    return "no split" in text or "no split-screen" in text or "no splitscreen" in text


def campaign_rules_text(note: str = "", rules: str = "") -> str:
    parts = [p.strip() for p in (rules, note) if p and str(p).strip()]
    return "\n".join(parts)


def env_flag(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()
