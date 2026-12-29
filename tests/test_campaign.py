import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from runner.campaign import (
    api_clip_band,
    filter_excluded_clips,
    is_short_source,
    parse_exclude_timestamps,
    parse_hms,
    plan_short_window,
)
from runner.errors import ClipError


def test_boxabl_length_is_short_source():
    # Reproduced from Drive file boxabl_11_casita_back_door.mp4: 15.4s.
    assert is_short_source(15.4)
    assert is_short_source(20.0)
    assert not is_short_source(90.0)


def test_old_gate_would_reject_boxabl():
    duration = 15.4
    min_source_seconds = 45
    rejected = min_source_seconds > 0 and 0 < duration < min_source_seconds
    assert rejected, "baseline: sources under 45s used to be rejected"


def test_short_window_keeps_boxabl_inside_12_to_20():
    start, end = plan_short_window(15.4, 12, 20)
    assert start == 0
    assert end == 15.4


def test_short_window_trims_to_max_length():
    start, end = plan_short_window(40.0, 12, 20, prefer_start=True)
    assert start == 0
    assert end == 20


def test_short_window_rejects_below_min():
    try:
        plan_short_window(8.0, 12, 20)
        assert False, "expected ClipError"
    except ClipError as e:
        assert e.code == "source_too_short"


def test_exclude_timestamps_parse_and_filter():
    ranges = parse_exclude_timestamps("12-18,40-55")
    assert ranges == [(12.0, 18.0), (40.0, 55.0)]
    clips = [
        {"start": 12.2, "end": 17.5, "title": "repeat"},
        {"start": 20.0, "end": 35.0, "title": "fresh"},
    ]
    kept = filter_excluded_clips(clips, ranges, 10)
    assert [c["title"] for c in kept] == ["fresh"]


def test_hms_and_api_band():
    assert parse_hms("1:30") == 90
    assert parse_hms("0:02:00") == 120
    lo, hi = api_clip_band(12, 16)  # campaign gap of 4s; API needs 5s
    assert hi >= lo + 5
