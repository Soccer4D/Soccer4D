"""One constant reconstruction rate for perception, fitting and replay."""

from __future__ import annotations

import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2


def _video_rate(path: Path) -> float:
    # Request the stream average as a rational, preserving e.g. 30000/1001.
    try:
        value = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                str(path.resolve()),
            ],
            text=True,
            timeout=15,
        )
        rate = Fraction(value.strip())
        if rate > 0:
            return float(rate)
    except (OSError, subprocess.SubprocessError, ValueError, ZeroDivisionError):
        pass

    capture = cv2.VideoCapture(str(path))
    try:
        return capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()


def resolve_fps(fps: float | None, *, video: Path | None = None, work_dir: Path | None = None) -> float:
    """Respect explicit overrides. Only consult an existing pack when resuming."""
    if fps is None and video is not None:
        fps = _video_rate(video)
    if fps is None and work_dir is not None:
        meta = work_dir / "vlm_pack" / "pack_meta.json"
        if meta.is_file():
            fps = json.loads(meta.read_text(encoding="utf-8")).get("fps")
    if fps is None:
        return 25.0
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite. Supply --fps for an unknown video rate.")
    return float(fps)
