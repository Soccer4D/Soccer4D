"""Unit tests for the migrated pseudo-label pipeline (no datasets, GPU, or weights required)."""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from soccer_recon.perception.data import sources
from soccer_recon.perception.pseudo_label_pipeline import (
    build_viz_webapp,
    common,
    run_pseudo_labels,
    verify_issia_alignment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sources_soccernet_v3_loader_and_flip(tmp_path, monkeypatch):
    game = "england_epl/2014-2015/demo_match"
    gdir = tmp_path / game
    gdir.mkdir(parents=True)
    labels = {
        "actions": {
            "0.png": {
                "imageMetadata": {"width": 100, "height": 50},
                "bboxes": [
                    {"class": "Player team left", "points": {"x1": 10, "y1": 5, "x2": 30, "y2": 45}},
                    {"class": "Main referee", "points": {"x1": 60, "y1": 10, "x2": 50, "y2": 40}},
                    {"class": "Staff members", "points": {"x1": 2, "y1": 2, "x2": 8, "y2": 12}},
                    {"class": "Ball", "points": {"x1": 40, "y1": 20, "x2": 44, "y2": 24}},
                    {"class": "Player team right", "points": {"x1": 99.6, "y1": 5, "x2": 100, "y2": 40}},
                ],
            }
        },
        "replays": {},
    }
    (gdir / "Labels-v3.json").write_text(json.dumps(labels), encoding="utf-8")

    fake_sn = types.ModuleType("SoccerNet")
    fake_utils = types.ModuleType("SoccerNet.utils")
    fake_utils.getListGames = lambda split, task="frames": [game]
    fake_sn.utils = fake_utils
    monkeypatch.setitem(sys.modules, "SoccerNet", fake_sn)
    monkeypatch.setitem(sys.modules, "SoccerNet.utils", fake_utils)

    samples = sources.load_soccernet_v3_split(tmp_path, split="valid")
    assert len(samples) == 1
    s = samples[0]
    assert s["sample_id"] == f"{game}/0.png"
    assert s["gt_boxes"] == [[10.0, 5.0, 30.0, 45.0], [50.0, 10.0, 60.0, 40.0]]
    assert s["ignore_boxes"] == [[2.0, 2.0, 8.0, 12.0]]
    assert sources.flip_boxes_horizontal([[10.0, 5.0, 30.0, 45.0]], 100) == [[70.0, 5.0, 90.0, 45.0]]


def test_align_sm_attributes_and_jersey_decoding():
    gt_boxes = np.array([[10, 10, 50, 90], [100, 10, 140, 90]], dtype=np.float32)
    sm_pred = {
        "det_boxes": np.array([[102, 12, 138, 88], [12, 10, 48, 90], [200, 200, 220, 240]], dtype=np.float32),
        "det_scores": np.array([0.92, 0.85, 0.99], dtype=np.float32),
        "det_role_ids": np.array([4, 3, 1], dtype=np.int16),
        "det_role_probs": np.array([0.88, 0.95, 0.90], dtype=np.float32),
        "det_jn_ids": np.array([100, 10, 1], dtype=np.int16),
        "det_jn_probs": np.array([0.99, 0.81, 0.77], dtype=np.float32),
        "det_dh_ids": np.array([9, 0, 9], dtype=np.int16),
        "det_dt_ids": np.array([10, 0, 1], dtype=np.int16),
    }
    attrs = common.align_sm_attributes_to_boxes(gt_boxes, ["gt", "gt"], sm_pred, iou_th=0.30)
    assert [a["box_idx"] for a in attrs] == [0, 1]
    assert attrs[0]["role"] == "player"
    assert attrs[0]["jersey_number"] == 10
    assert attrs[0]["digit_head"] == 1 and attrs[0]["digit_tail"] == 0
    assert attrs[1]["role"] == "referee"
    assert attrs[1]["jersey_number"] is None


def test_scheme_a_referee_gating_camera_and_homography():
    # Simple overhead pinhole camera looking straight down from (0, 0, 20)
    K = np.array([[1000.0, 0.0, 500.0], [0.0, 1000.0, 500.0], [0.0, 0.0, 1.0]])
    R = np.diag([1.0, -1.0, -1.0])
    C = np.array([0.0, 0.0, 20.0])
    cam = {"K": K.tolist(), "R": R.tolist(), "C": C.tolist()}

    # Foot at (500, 500) projects to (0, 0) on-pitch; foot at (500, 5000) is far off-pitch
    assert common.project_foot_via_camera(500.0, 500.0, K, R, C) == pytest.approx((0.0, 0.0))

    existing = np.array([[100, 100, 140, 180]], dtype=np.float32)
    yolo_boxes = np.array([
        [102, 102, 138, 178],  # overlaps existing player -> rejected
        [480, 420, 520, 500],  # on-pitch referee -> kept
        [480, 4000, 520, 4080],  # off-pitch spectator -> rejected
    ], dtype=np.float32)
    yolo_scores = np.array([0.95, 0.80, 0.90], dtype=np.float32)
    sm_pred = {
        "keypoints": [],
        "det_boxes": yolo_boxes.copy(),
        "det_scores": np.array([0.90, 0.82, 0.88], dtype=np.float32),
        "det_role_ids": np.array([3, 4, 4], dtype=np.int16),
        "det_role_probs": np.array([0.90, 0.91, 0.85], dtype=np.float32),
    }
    added = common.gate_self_referees_scheme_a(
        existing_players_xyxy=existing,
        yolo_boxes=yolo_boxes,
        yolo_scores=yolo_scores,
        sm_pred=sm_pred,
        width=1000,
        height=1000,
        self_camera=cam,
    )
    assert len(added) == 1
    assert added[0]["gate_source"] == "self_camera"
    assert added[0]["sm_role"] == "referee"
    assert added[0]["pitch_xy_m"] == [0.0, 0.0]

    # Verify homography fitting from SoccerMaster ground keypoints
    kp_ids = [0, 2, 27, 29, 50]
    kps = []
    for kid in kp_ids:
        wx, wy = common.KP_WORLD_57_CENTERED[kid]
        u = 500.0 + wx * 5.0
        v = 500.0 + wy * 5.0
        kps.append([kid, u, v, 0.95])
    H = common.fit_homography_from_sm_keypoints(kps, width=1000.0, height=1000.0)
    assert H is not None
    assert common.project_foot_via_homography(500.0, 500.0, H) == pytest.approx((0.0, 0.0), abs=1e-3)


def test_letterbox_unpad_and_siglip_config(tmp_path):
    bgr = np.full((1080, 1920, 3), 128, dtype=np.uint8)
    lb = common.preprocess_bgr_letterbox_u8(bgr, imgsz=1280, stride=32)
    assert lb.shape == (3, 736, 1280)
    sm_t = common.sm_tensor_from_letterboxed_bchw_u8(
        lb.unsqueeze(0),
        torch.tensor([[1080, 1920]], dtype=torch.int64),
        device="cpu",
        image_size=512,
    )
    assert sm_t.shape == (1, 3, 512, 512)
    assert float(sm_t.min()) >= -1.0 and float(sm_t.max()) <= 1.0

    cfg_dir = common.ensure_siglip_config(tmp_path / "siglip2_cfg")
    cfg_json = json.loads((cfg_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["vision_config"]["image_size"] == 512
    assert cfg_json["vision_config"]["num_hidden_layers"] == 24
    assert cfg_json["text_config"]["hidden_size"] == 1024


def test_ms_deform_attn_pytorch_fallback():
    val = torch.ones((1, 4 + 1, 2, 4), dtype=torch.float32)
    shapes = torch.tensor([[2, 2], [1, 1]], dtype=torch.int64)
    starts = torch.tensor([0, 4], dtype=torch.int64)
    locs = torch.full((1, 3, 2, 2, 2, 2), 0.5, dtype=torch.float32)
    weights = torch.full((1, 3, 2, 2, 2), 0.25, dtype=torch.float32)
    out = common._ms_deform_attn_forward_pytorch(val, shapes, starts, locs, weights, 64)
    assert out.shape == (1, 3, 8)
    assert torch.allclose(out, torch.ones_like(out))


def test_issia_alignment_delta_sweep():
    xgtf_boxes = {
        406: [[10.0, 20.0, 50.0, 100.0], [200.0, 30.0, 240.0, 110.0]],
        446: [[30.0, 40.0, 70.0, 120.0]],
    }
    # video_frame - delta = xgtf_frame -> with delta = -6, video frames 400 and 440 match xgtf 406 and 446
    frame_ids = [400, 440]
    preds = [
        {
            "det_boxes": np.array([[10, 20, 50, 100], [200, 30, 240, 110]], dtype=np.float32),
            "det_scores": np.array([0.95, 0.90], dtype=np.float32),
        },
        {
            "det_boxes": np.array([[30, 40, 70, 120]], dtype=np.float32),
            "det_scores": np.array([0.92], dtype=np.float32),
        },
    ]
    f1, delta, prec, rec = verify_issia_alignment.find_best_delta_for_flip(
        frame_ids, preds, xgtf_boxes, width=1920, height=1088
    )
    assert delta == -6
    assert f1 == pytest.approx(1.0)
    assert prec == pytest.approx(1.0)
    assert rec == pytest.approx(1.0)


def test_summarize_manifest_and_lpt(tmp_path):
    buckets = run_pseudo_labels._lpt_assign([(10, "a"), (5, "b"), (4, "c"), (3, "d")], 2)
    assert len(buckets) == 2
    assert sum(len(b) for b in buckets) == 4

    out_root = tmp_path / "pseudo_labels"
    rec = {
        "dataset": "soccernet_v3",
        "split": "valid",
        "sample_id": "g/0.png",
        "game": "g",
        "group": "actions",
        "image_path": "data/soccernet_v3/g/0.png",
        "width": 1920,
        "height": 1080,
        "num_gt_persons": 1,
        "ball_pseudo": run_pseudo_labels._format_ball_pseudo(
            {"boxes": np.array([[10, 20, 18, 28]], dtype=np.float32), "scores": np.array([0.62], dtype=np.float32)},
            "yolo-sn-ball-opt.pt",
            1280,
            0.10,
        ),
        "sm_spatial": {
            "keypoints": [[50, 960.0, 540.0, 0.9]],
            "lines": [[12, 960.0, 100.0, 0.9, 960.0, 900.0, 0.8]],
            "person_attributes": [
                {
                    "box_idx": 0,
                    "source": "gt",
                    "match_iou": 0.85,
                    "sm_score": 0.93,
                    "role": "player",
                    "role_prob": 0.95,
                    "jersey_number": 7,
                    "jersey_prob": 0.8,
                    "digit_head": None,
                    "digit_tail": 7,
                }
            ],
        },
    }
    run_pseudo_labels._atomic_write_jsonl_gz(out_root / "soccernet_v3/valid.jsonl.gz", [rec])
    args = run_pseudo_labels.build_arg_parser().parse_args(
        ["--mode", "summarize", "--output-root", str(out_root)]
    )
    manifest = run_pseudo_labels.mode_summarize(args)
    assert (out_root / "manifest.json").is_file()
    sn_valid = manifest["datasets"]["soccernet_v3"]["valid"]
    assert sn_valid["frames"] == 1
    assert sn_valid["ball_detected_ge050"] == 1
    assert sn_valid["role_counts"] == {"player": 1}

    # Verify build_viz_webapp helper round-trip
    persons = build_viz_webapp._build_persons_list([[10, 10, 40, 80]], "gt", [], rec["sm_spatial"]["person_attributes"])
    assert persons[0]["attr"]["jn_consistent"] is True
    stats = build_viz_webapp._compute_stats(persons, rec["ball_pseudo"], rec["sm_spatial"]["keypoints"], rec["sm_spatial"]["lines"])
    assert stats["n_ball_ge25"] == 1 and stats["n_valid_jn"] == 1


@pytest.mark.parametrize(
    "module_name",
    [
        "soccer_recon.perception.pseudo_label_pipeline.precompute_worldpose_gt",
        "soccer_recon.perception.pseudo_label_pipeline.verify_issia_alignment",
        "soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels",
        "soccer_recon.perception.pseudo_label_pipeline.build_viz_webapp",
    ],
)
def test_cli_help_entrypoints(module_name):
    proc = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{module_name} --help failed:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()
