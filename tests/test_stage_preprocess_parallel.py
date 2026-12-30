"""Equivalence and ordering checks for parallel Stage 0, with no model downloads."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from soccer_recon.perception.ball_subpixel_refiner import refine_sequence_ball_centers
from soccer_recon.calibration.pitch_line_refiner import _dilate_at_candidates
from soccer_recon.reconstruction import stage_preprocess as stage
from soccer_recon.reconstruction.stage_preprocess import (
    _default_refine_workers,
    _inference_devices,
    _inference_shards,
    _merge_features,
)
from soccer_recon.calibration.camera_ball_refiner import _moving_cameras, load_frame_records


@pytest.mark.parametrize("frames,workers", [(1, 8), (8, 2), (9, 2), (24, 1), (55, 3), (878, 8)])
def test_frame_features_are_merged_before_temporal_inference(frames, workers):
    shards = _inference_shards(frames, workers)
    assert len(shards) == min(workers, (frames + 7) // 8)
    assert sorted(i for shard in shards for i in shard) == list(range(frames))

    raw = np.arange(frames * 12, dtype=np.float16).reshape(frames, 3, 4)
    parts = []
    for shard in shards:
        # Preserve all original YOLO batches, including a partial final one.
        for j in range(0, len(shard), 8):
            first = shard[j]
            assert first % 8 == 0
            assert shard[j:j + 8] == list(range(first, min(frames, first + 8)))
        parts.append((shard, [-i for i in shard], {"raw": raw[shard], "optional": None}))
    cams, detections, features = _merge_features(parts, shards)
    assert cams == list(range(frames))
    assert detections == [-i for i in range(frames)]
    assert features["optional"] is None
    assert features["raw"].dtype == raw.dtype
    np.testing.assert_array_equal(features["raw"], raw)


def test_inconsistent_optional_feature_fails():
    parts = [([1], [2], {"crop": None}), ([3], [4], {"crop": np.ones((1, 2))})]
    with pytest.raises(RuntimeError, match="crop"):
        _merge_features(parts, [[0], [1]])


def test_inference_merge_never_broadcasts_missing_samples():
    shards = [[0], [1, 2]]
    for incomplete in ({}, {"crop": np.ones((1, 2))}, {"crop": np.ones((2, 2), dtype=np.float16)}):
        parts = [([1], [2], {"crop": np.ones((1, 2))}), ([3, 4], [5, 6], incomplete)]
        with pytest.raises(RuntimeError):
            _merge_features(parts, shards)


def test_interactive_defaults_to_serial_geometry(monkeypatch):
    monkeypatch.setattr(sys.modules["__main__"], "__file__", "<stdin>", raising=False)
    assert _default_refine_workers() == 1


def test_device_override_is_explicit():
    assert _inference_devices("cpu", None) == ["cpu"]
    assert _inference_devices("cuda:0", "cuda:2, cuda:1") == ["cuda:2", "cuda:1"]
    for override in ("", "cuda:0,", "cuda:0,cuda:0", "cpu,cuda:1", "cuda:-1"):
        with pytest.raises(ValueError, match="inference-devices"):
            _inference_devices("cuda:0", override)


@pytest.mark.parametrize("radius", [17, 47])
def test_sparse_ellipse_is_exact_near_edges(radius):
    rng = np.random.default_rng(891)
    shape = (317, 491)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for fill in (0.0, 0.0001, 0.5):
        turf = (rng.random(shape) < fill).astype(np.uint8)
        turf[:3, :3] = 1
        turf[-1, -1] = 1
        candidates = (rng.random(shape) < 0.01).astype(np.uint8)
        candidates[0, :] = 1
        candidates[:, -1] = 1
        actual = _dilate_at_candidates(turf, candidates, radius)
        np.testing.assert_array_equal(actual, cv2.dilate(turf, kernel) & candidates)


def test_parallel_json_reads_order_by_record_id_and_reject_duplicates(tmp_path):
    for index in range(25):
        (tmp_path / f"{index}.json").write_text(json.dumps({"frame_id": 25 - index}))
    paths, records = load_frame_records(tmp_path)
    assert [int(p.stem) for p in paths] == list(reversed(range(25)))
    assert [r["frame_id"] for r in records] == list(range(1, 26))
    (tmp_path / "dup.json").write_text('{"frame_id":2}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_frame_records(tmp_path)


def test_camera_and_subpixel_workers_preserve_measurements(tmp_path):
    k = np.array([[125.0, 0.0, 80.0], [0.0, 125.0, 65.0], [0.0, 0.0, 1.0]])
    cam = (k, np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, 84.0]))
    tasks, recs, paths = [], [], []
    for i in range(8):
        frame = np.full((130, 160, 3), (42, 125, 43), np.uint8)
        cv2.line(frame, (0, 90), (159, 90), (242, 242, 242), 2)
        x = 40 + i
        cv2.circle(frame, (x, 40), 4, (251, 251, 251), -1)
        path = str(tmp_path / f"{i}.png")
        assert cv2.imwrite(path, frame)
        tasks.append((i, path, cam, [], 105.0, 68.0))
        recs.append({"frame_id": 78 + i, "ball": {"bbox_xyxy": [x-5, 35, x+5, 45]}})
        paths.append(path)
    assert list(_moving_cameras(tasks, 1)) == list(_moving_cameras(tasks, 2))
    serial = refine_sequence_ball_centers(recs, paths)
    parallel = refine_sequence_ball_centers(recs, paths, workers=4)
    assert serial["n_accepted"] > 0
    for result in (parallel, serial):
        result.pop("elapsed_ms")
    assert parallel == serial


def test_shards_preserve_warmup_and_fractional_timebase(tmp_path, monkeypatch):
    """Stand in for GPU inference while exercising actual image IO, merge and frame exports."""
    images = tmp_path / "frames"
    images.mkdir()
    for fid in range(34):
        assert cv2.imwrite(str(images / f"{fid}.png"), np.full((4, 4, 3), fid, dtype=np.uint8))
    fps = 30000 / 1001

    class Engine:
        def predict_sequence_ball_heights(self, *, frame_ids, samples):
            assert self.fps == fps
            # Start 26 includes 24 earlier frames and omits frames 0 and 1.
            np.testing.assert_array_equal(frame_ids, np.arange(2, 34))
            np.testing.assert_array_equal(frame_ids, samples)
            return frame_ids.tolist()

    def features(frames, device, height_dir, *, primary, camera_workers):
        ids = [int(frame[0, 0, 0]) if primary else int(frame.stem) for frame in frames]
        part = (ids, ids, {"samples": np.asarray(ids)})
        return (Engine(), part) if primary else part

    monkeypatch.setattr(stage, "ProcessPoolExecutor", lambda max_workers, **kw: ThreadPoolExecutor(max_workers))
    monkeypatch.setattr(stage, "_infer_features", features)
    monkeypatch.setitem(sys.modules, "soccer_recon.perception.infer_unified",
                        SimpleNamespace(build_slim_frame_record=lambda **kw: kw))
    out = tmp_path / "raw"
    stage._run_unified_inference_if_needed(
        work_raw_dir=out, images_dir=images, video_path=None, frame_start=26, frame_end=33,
        fps=fps, inference_devices="cuda:0,cuda:1",
    )
    paths, records = load_frame_records(out)
    assert len(paths) == 8
    for fid, record in enumerate(records, 26):
        assert record["frame_id"] == record["cam_block"] == record["objects"] == record["ball_rec"] == fid
