"""Preserve the source time scale across planning, fitting and cached inputs."""

import json
import sys
from unittest.mock import Mock

import pytest

from soccer_recon.reconstruction import (
    frame_rate,
    run_api_reconstruction,
    stage_preprocess,
    stage_reconstruct,
)
from soccer_recon.reconstruction.frame_rate import resolve_fps


def test_video_rate_and_overrides(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    probe = Mock(return_value="30000/1001\n")
    monkeypatch.setattr(frame_rate.subprocess, "check_output", probe)
    assert resolve_fps(None, video=video) == 30000 / 1001
    assert resolve_fps(50, video=video) == 50
    assert resolve_fps(None) == 25
    probe.assert_called_once()
    for value in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive"):
            resolve_fps(value, video=video)


@pytest.mark.parametrize("answer", ["0/0", "N/A", FileNotFoundError()])
def test_video_fallback_uses_decoder_or_requires_override(monkeypatch, tmp_path, answer):
    video = tmp_path / "clip.mp4"
    monkeypatch.setattr(frame_rate.subprocess, "check_output", Mock(side_effect=[answer, answer]))
    capture = Mock()
    capture.get.side_effect = [30, 0]
    monkeypatch.setattr(frame_rate.cv2, "VideoCapture", Mock(return_value=capture))
    assert resolve_fps(None, video=video) == 30
    with pytest.raises(ValueError, match="--fps"):
        resolve_fps(None, video=video)
    assert capture.release.call_count == 2


@pytest.mark.parametrize("module", [stage_preprocess, run_api_reconstruction])
def test_both_entry_points_read_video_rate_before_perception(tmp_path, monkeypatch, module):
    video = tmp_path / "clip.mp4"
    args = ["cmd", "--work-dir", str(tmp_path), "--video", str(video)]
    if module is run_api_reconstruction:
        args += ["--provider", "mock"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(frame_rate, "_video_rate", Mock(return_value=30000 / 1001))
    inference = Mock(side_effect=RuntimeError("stop before inference"))
    monkeypatch.setattr(stage_preprocess, "_run_unified_inference_if_needed", inference)
    with pytest.raises(RuntimeError, match="stop before inference"):
        module.main()
    assert inference.call_args.kwargs["fps"] == 30000 / 1001
    frame_rate._video_rate.assert_called_once_with(video)


def test_chat_uses_pack_fps_before_fitting(tmp_path, monkeypatch):
    pack = tmp_path / "vlm_pack"
    pack.mkdir()
    (pack / "pack_meta.json").write_text(json.dumps({"fps": 30000 / 1001}))
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["cmd", "--work-dir", str(tmp_path), "--plan", str(plan)])
    fit = Mock(side_effect=RuntimeError("stop before fitting"))
    monkeypatch.setattr(stage_reconstruct, "run_stage_reconstruct", fit)
    with pytest.raises(RuntimeError, match="stop before fitting"):
        stage_reconstruct.main()
    assert fit.call_args.kwargs["fps"] == 30000 / 1001
    assert resolve_fps(50, work_dir=tmp_path) == 50
