"""Unit tests for SMPL-X-free checkpoint sanitization and strict loader validation."""
import pytest

from soccer_recon.perception.checkpoint_utils import (
    SMPL_LAYER_KEY_PREFIX,
    prepare_soccer_yolo_state_dict,
    sanitize_unified_payload,
    strip_smpl_layer_keys,
    validate_soccer_yolo_load_result,
)


def test_strip_smpl_layer_keys_preserves_learned_weights_and_mean_init():
    sd = {
        "detector.model.0.conv.weight": 1,
        "mesh_head.init_pose_6d": 2,
        "mesh_head.init_betas": 3,
        "mesh_head.cam_mlp.0.weight": 4,
        "mesh_head.smpl_layer.bm.v_template": 5,
        "mesh_head.smpl_layer.bm.posedirs": 6,
        "ball_height_head.temporal.0.weight": 7,
    }
    clean = strip_smpl_layer_keys(sd)
    assert set(clean.keys()) == {
        "detector.model.0.conv.weight",
        "mesh_head.init_pose_6d",
        "mesh_head.init_betas",
        "mesh_head.cam_mlp.0.weight",
        "ball_height_head.temporal.0.weight",
    }


def test_prepare_soccer_yolo_state_dict_filters_disabled_heads_and_smpl_layer():
    sd = {
        "detector.model.0.conv.weight": 1,
        "mesh_head.cam_mlp.0.weight": 2,
        "mesh_head.smpl_layer.bm.v_template": 3,
        "ball_height_head.residual.0.weight": 4,
    }
    full = prepare_soccer_yolo_state_dict(sd, enable_mesh=True, enable_ball_height=True)
    assert set(full) == {
        "detector.model.0.conv.weight",
        "mesh_head.cam_mlp.0.weight",
        "ball_height_head.residual.0.weight",
    }
    det_only = prepare_soccer_yolo_state_dict(sd, enable_mesh=False, enable_ball_height=False)
    assert set(det_only) == {"detector.model.0.conv.weight"}


def test_validate_soccer_yolo_load_result_allows_only_smpl_and_optional_ball_height():
    validate_soccer_yolo_load_result(
        missing=[f"{SMPL_LAYER_KEY_PREFIX}bm.v_template", f"{SMPL_LAYER_KEY_PREFIX}bm.posedirs"],
        unexpected=[],
    )
    validate_soccer_yolo_load_result(
        missing=[f"{SMPL_LAYER_KEY_PREFIX}bm.v_template", "ball_height_head.residual.0.weight"],
        unexpected=[],
        allow_missing_ball_height=True,
    )
    with pytest.raises(RuntimeError, match="missing="):
        validate_soccer_yolo_load_result(
            missing=["ball_height_head.residual.0.weight"],
            unexpected=[],
            allow_missing_ball_height=False,
        )
    with pytest.raises(RuntimeError, match="missing="):
        validate_soccer_yolo_load_result(
            missing=["mesh_head.cam_mlp.0.weight"],
            unexpected=[],
        )
    with pytest.raises(RuntimeError, match="unexpected="):
        validate_soccer_yolo_load_result(
            missing=[],
            unexpected=["detector.extra.weight"],
        )


def test_sanitize_unified_payload_strips_smpl_buffers_and_local_paths():
    payload = {
        "arch": "p2",
        "base_checkpoint": "/data/algorithm--trz2/duankaiwen/soccer/outputs/last.pt",
        "ema": {
            "detector.model.0.conv.weight": "w0",
            "mesh_head.init_pose_6d": "p0",
            "mesh_head.smpl_layer.bm.v_template": "smpl_v",
            "mesh_head.smpl_layer.bm.posedirs": "smpl_p",
        },
        "ball_height_ensemble": [
            {
                "seed": 0,
                "source_checkpoint": "/tmp/private/seed0/best.pt",
                "state_dict": {"residual.0.weight": "bh0"},
            }
        ],
    }
    clean, removed = sanitize_unified_payload(payload)
    assert removed == [
        "ema.mesh_head.smpl_layer.bm.posedirs",
        "ema.mesh_head.smpl_layer.bm.v_template",
    ]
    assert clean["base_checkpoint"] == "last.pt"
    assert clean["ball_height_ensemble"][0]["source_checkpoint"] == "best.pt"
    assert set(clean["ema"]) == {"detector.model.0.conv.weight", "mesh_head.init_pose_6d"}
    # Original payload is untouched
    assert "mesh_head.smpl_layer.bm.v_template" in payload["ema"]
