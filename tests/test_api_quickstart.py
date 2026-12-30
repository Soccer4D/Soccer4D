"""The public entry point works without a PYTHONPATH, a GPU or a live model."""
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import cv2
import pytest

from scripts import api_reconstruct as cli
from soccer_recon.reconstruction import run_api_reconstruction as api
from soccer_recon.reconstruction import stage_preprocess as preprocess

EXAMPLE = cli.ROOT / "configs/vlm_api_config.example.yaml"


@pytest.fixture
def parse(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    (tmp_path / "frames").mkdir()

    def run(*args):
        return cli._parse_args(api.build_parser(quickstart=True), ["--config", str(EXAMPLE), *args])

    return run


def test_public_help_from_outside_repository(tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(cli.ROOT / "scripts/api_reconstruct.py"), "--help"],
        cwd=tmp_path, env=env, check=True, capture_output=True, text=True, timeout=40,
    )
    assert "--video clip.mp4" in result.stdout and "--images-dir frames --fps 50" in result.stdout
    assert "--help-all" in result.stdout and "--review-steps" not in result.stdout
    assert not (tmp_path / "outputs").exists()


def test_whole_sequence_auto_output_and_legacy_defaults(parse):
    first = parse("--images-dir", "frames", "--fps", "50", "--preview")
    second = parse("--images-dir", "frames", "--fps", "50")
    assert first.preview and not second.preview
    assert first.work_dir.is_dir() and second.work_dir.is_dir() and first.work_dir != second.work_dir
    assert first.fps == 50 and first.frame_start is first.frame_end is None
    assert first.visual_review and first.review_rounds == 2 and first.review_window == 60
    assert first.review_actor is None and first.inference_devices is None
    assert not api.build_parser().parse_args([]).visual_review
    explicit = parse("--images-dir", "frames", "--fps", "50", "--frame-start", "1", "--frame-end", "878",
                     "--review-rounds", "1", "--review-actor", "p1,p4", "--work-dir", "custom")
    assert (explicit.frame_start, explicit.frame_end, explicit.review_rounds) == (1, 878, 1)
    assert explicit.work_dir == Path("custom") and explicit.review_actor == ["p1", "p4"]


def test_clip_uses_video_rate_unless_overridden(parse, monkeypatch):
    Path("clip.mp4").touch()
    capture = Mock()
    capture.get.return_value = 30000 / 1001
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=FileNotFoundError))
    open_video = Mock(return_value=capture)
    monkeypatch.setattr(cv2, "VideoCapture", open_video)
    assert parse("--video", "clip.mp4").fps == 30000 / 1001
    assert parse("--video", "clip.mp4", "--fps", "50").fps == 50
    open_video.assert_called_once()
    capture.release.assert_called_once()
    capture.get.return_value = 0
    with pytest.raises(SystemExit):
        parse("--video", "clip.mp4")


def test_allocation_respects_single_gpu_override(parse, monkeypatch):
    import torch

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,6")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    auto = parse("--images-dir", "frames", "--fps", "25")
    assert preprocess._inference_devices(auto.device, auto.inference_devices) == ["cuda:0", "cuda:1"]
    single = parse("--images-dir", "frames", "--fps", "25", "--device", "cuda:1", "--no-visual-review")
    assert single.inference_devices is None and single.device == "cuda:1" and not single.visual_review


def test_missing_settings_and_ambiguous_source_fail_before_launch(parse):
    for flags in ([], ["--images-dir", "frames"], ["--review-base", "initial"],
                  ["--images-dir", "frames", "--fps", "50", "--config", "missing.yaml"],
                  ["--images-dir", "frames", "--raw-dir", "frames", "--fps", "50"],
                  ["--images-dir", "frames", "--fps", "50", "--frame-start", "3", "--frame-end", "1"]):
        with pytest.raises(SystemExit) as exc:
            parse(*flags)
        assert exc.value.code == 2
    assert not Path("outputs").exists()


def test_resume_and_offline_replay_skip_fps_and_avoid_model_lookup(parse):
    resume = parse("--review-base", "old/initial", "--work-dir", "old")
    assert resume.work_dir == Path("old") and resume.fps is None
    restore = parse("--review-bundle", "bundle", "--config", "missing", "--images-dir", "frames")
    assert restore.fps is None and restore.work_dir.is_dir()
    assert parse("--list-models").work_dir is None


def test_missing_credential_fails_before_perception(parse, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(api, "run_stage_preprocess", Mock(side_effect=AssertionError("unexpected inference")))
    args = parse("--images-dir", "frames", "--fps", "50")
    with pytest.raises(SystemExit):
        api.run_pipeline(api.build_parser(quickstart=True), args, check_config=True)
    assert "Missing API key" in capsys.readouterr().err
    api.run_stage_preprocess.assert_not_called()
