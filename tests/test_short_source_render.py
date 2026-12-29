import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from runner.download import probe_duration
from runner.media import probe_size, render_short_source

FFMPEG = shutil.which("ffmpeg")


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg is required")
def test_short_source_reframes_and_writes_vertical_clip(tmp_path):
    src = tmp_path / "short20.mp4"
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=20",
        "-t", "20", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert probe_duration(str(src)) >= 19
    out, transcript = render_short_source(str(src), str(tmp_path / "work"), layout="blur", style="toy")
    assert os.path.exists(out)
    w, h = probe_size(out)
    assert (w, h) == (1080, 1920)
    assert probe_duration(out) >= 15
    assert "segments" in transcript
