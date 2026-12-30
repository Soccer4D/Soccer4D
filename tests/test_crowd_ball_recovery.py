"""Synthetic panning-camera tests for Stage-0 airborne crowd-ball recovery."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from soccer_recon.reconstruction.ball3d_physics_wrapper import parse_frame_ball_2d, parse_frame_ball_height
from soccer_recon.reconstruction.crowd_ball_recovery import _sim_aero, recover_airborne_ball_gaps


def _make_panning_clip(tmp_path: Path, *, draw_ball_in_gap: bool = True, flat_ground: bool = False):
    """Render a synthetic textured broadcast scene with a panning tripod camera and a 3D ballistic arc."""
    raw_dir = tmp_path / "raw_jsons"
    raw_dir.mkdir(parents=True)
    fps = 25.0
    n_frames = 55
    W, H = 640, 360
    dt = 1.0 / fps

    rng = np.random.default_rng(7)
    pano_w, pano_h = 1280, 720
    pano = rng.integers(45, 115, size=(pano_h, pano_w, 3), dtype=np.uint8)
    for _ in range(250):
        x, y = int(rng.integers(0, pano_w)), int(rng.integers(0, pano_h))
        col = tuple(int(c) for c in rng.integers(30, 150, size=3))
        cv2.rectangle(pano, (x, y), (min(pano_w - 1, x + 14), min(pano_h - 1, y + 9)), col, -1)
    pano = cv2.GaussianBlur(pano, (3, 3), 0.7)

    C = np.array([0.0, -48.0, 16.0], dtype=np.float64)
    K = np.array([[760.0, 0.0, W / 2.0], [0.0, 760.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    if flat_ground:
        pts = np.column_stack([np.linspace(-10.0, -2.0, n_frames), np.zeros(n_frames), np.full(n_frames, 0.11)])
    else:
        p0 = np.array([-18.0, 4.0, 0.25])
        v0 = np.array([16.5, -2.0, 12.2])
        pts = _sim_aero(p0, v0, 0.011, np.array([0.0, 0.0, 0.0]), n_frames, dt)

    recs = []
    json_paths = []
    gt_uv = {}
    gap_lo, gap_hi = 10, 38
    for i in range(n_frames):
        fid = 100 + i
        yaw = math.radians(-16.0 + 32.0 * (i / (n_frames - 1)))
        pitch = math.radians(-10.0)
        fwd = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.vstack([right, down, fwd])

        R_ref = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        K_pano = np.array([[760.0, 0.0, pano_w / 2.0], [0.0, 760.0, pano_h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_p2c = K @ R @ R_ref.T @ np.linalg.inv(K_pano)
        im = cv2.warpPerspective(pano, H_p2c, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        xc = R @ (pts[i] - C)
        u = float(K[0, 0] * (xc[0] / xc[2]) + K[0, 2])
        v = float(K[1, 1] * (xc[1] / xc[2]) + K[1, 2])
        gt_uv[fid] = np.array([u, v], dtype=np.float64)

        in_gap = gap_lo <= i <= gap_hi
        if (not in_gap) or draw_ball_in_gap:
            cv2.circle(im, (int(round(u)), int(round(v))), 4, (245, 245, 245), -1, cv2.LINE_AA)

        img_name = f"{fid:011d}.jpg"
        assert cv2.imwrite(str(raw_dir / img_name), im)

        ball_rec = None
        if not in_gap:
            ball_rec = {
                "bbox_xyxy": [u - 5.0, v - 5.0, u + 5.0, v + 5.0],
                "uv_subpixel": [round(u, 3), round(v, 3)],
                "score": 0.9,
                "height_m": round(float(pts[i, 2]), 3),
            }
        elif i == 18 and draw_ball_in_gap and not flat_ground:
            ball_rec = {
                "bbox_xyxy": [u - 80.0, min(H - 12.0, v + 110.0), u - 70.0, min(H - 2.0, v + 120.0)],
                "score": 0.35,
                "height_m": 0.45,
            }

        rec = {
            "frame_id": fid,
            "image": img_name,
            "image_wh": [W, H],
            "camera_valid": True,
            "camera": {"K": K.tolist(), "R": R.tolist(), "C": C.tolist()},
            "camera_refined": {"K": K.tolist(), "R": R.tolist(), "C": C.tolist(), "k1": 0.0},
            "ball": ball_rec,
            "objects": [],
        }
        jp = raw_dir / f"{fid:011d}.json"
        jp.write_text(json.dumps(rec), encoding="utf-8")
        recs.append(rec)
        json_paths.append(jp)
    return raw_dir, recs, json_paths, gt_uv, fps, (100 + gap_lo, 100 + gap_hi)


def test_crowd_ball_recovery_recovers_panning_arc_and_replaces_isolated_outlier(tmp_path):
    raw_dir, recs, json_paths, gt_uv, fps, (g_lo, g_hi) = _make_panning_clip(tmp_path, draw_ball_in_gap=True)
    summary = recover_airborne_ball_gaps(raw_dir, recs, fps=fps, json_paths=json_paths)
    assert summary["n_gaps_probed"] == 1
    assert summary["n_gaps_accepted"] == 1
    assert summary["n_frames_recovered"] >= 24

    errs = []
    for r in recs:
        fid = r["frame_id"]
        if g_lo <= fid <= g_hi and "ball_recovered" in r:
            u, v, _, _ = parse_frame_ball_2d(r)
            errs.append(float(np.linalg.norm(np.array([u, v]) - gt_uv[fid])))
    assert len(errs) >= 24
    assert float(np.median(errs)) < 2.0

    outlier_rec = next(r for r in recs if r["frame_id"] == 118)
    assert outlier_rec["ball"] is not None
    assert outlier_rec["ball_recovered"]["replaces_outlier"] is True
    assert parse_frame_ball_height(outlier_rec) is None
    u_out, v_out, _, _ = parse_frame_ball_2d(outlier_rec)
    assert float(np.linalg.norm(np.array([u_out, v_out]) - gt_uv[118])) < 2.5

    reused = recover_airborne_ball_gaps(raw_dir, recs, fps=fps, json_paths=json_paths, skip_if_present=True)
    assert reused["gaps"][0].get("reused") is True


def test_crowd_ball_recovery_rejects_empty_gap_without_hallucinating(tmp_path):
    raw_dir, recs, json_paths, _, fps, _ = _make_panning_clip(tmp_path, draw_ball_in_gap=False)
    summary = recover_airborne_ball_gaps(raw_dir, recs, fps=fps, json_paths=json_paths)
    assert summary["n_gaps_accepted"] == 0
    assert summary["n_frames_recovered"] == 0
    assert all("ball_recovered" not in r for r in recs)


def test_crowd_ball_recovery_skips_non_airborne_ground_occlusion(tmp_path):
    raw_dir, recs, json_paths, _, fps, _ = _make_panning_clip(tmp_path, draw_ball_in_gap=False, flat_ground=True)
    summary = recover_airborne_ball_gaps(raw_dir, recs, fps=fps, json_paths=json_paths)
    assert summary["n_gaps_probed"] == 0
    assert summary["n_frames_recovered"] == 0


def test_parallel_recovery_preserves_measurements(tmp_path):
    raw_dir, recs, paths, _, fps, _ = _make_panning_clip(tmp_path)
    parallel = [json.loads(path.read_text()) for path in paths]
    serial_report = recover_airborne_ball_gaps(raw_dir, recs, fps=fps, json_paths=paths)
    parallel_report = recover_airborne_ball_gaps(raw_dir, parallel, fps=fps, json_paths=paths, workers=4)
    assert serial_report["n_frames_recovered"] > 0
    assert serial_report["gaps"] == parallel_report["gaps"]
    assert parallel == recs
