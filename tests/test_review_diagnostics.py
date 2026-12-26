"""Round-trip world rotations and review flags on tiny, local replay files."""

import json
import struct

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from soccer_recon.reconstruction.review_diagnostics import alerts, head_directions


def _write(path, obj):
    path.write_text(json.dumps(obj))


def _orientation(yaw=0, elevation=0, roll=0):
    basis = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    return Rotation.from_euler("ZYX", [yaw, -elevation, roll], degrees=True).as_matrix() @ basis


def _clip(root, angles, fps=50):
    web = root / "web"
    web.mkdir(exist_ok=True)
    frames, ids, offsets, matrices = [], [], [0], []
    _write(
        web / "players_appearance.json", {"actors": [{"id": "a", "actorIdx": 1}, {"id": "b", "actorIdx": 0}]}
    )
    for i, head in enumerate(angles):
        players = []
        if head is not None:
            players.append({"id": "a", "sourceId": "p7"})
            ids.append(1)
            mat = np.zeros((22, 3, 4), dtype="<f4")
            mat[:, :, :3] = _orientation()
            mat[15, :, :3] = _orientation(*head)
            matrices.append(mat)
            if i == 0:
                # Animation order differs from the JSON order. Legacy IDs need no alias.
                players.insert(0, {"id": "b"})
                ids.append(0)
                fixed = mat.copy()
                fixed[15, :, :3] = _orientation()
                matrices.append(fixed)
        offsets.append(len(ids))
        camera = {"R": Rotation.from_euler("z", 30, degrees=True).as_matrix().tolist()}
        frames.append({"frameId": 201 + i, "players": players, "camera": camera})
    _write(web / "data.json", {"frames": frames, "meta": {"fps": fps}})
    (web / "smplx_anim.bin").write_bytes(
        struct.pack("<II", len(frames), len(ids))
        + np.asarray(offsets, dtype="<u4").tobytes()
        + bytes(ids)
        + bytes((-len(ids)) % 4)
        + np.asarray(matrices, dtype="<f4").tobytes()
    )
    return web, {f["frameId"]: f for f in frames}


def test_head_angles_use_source_track_slots_camera_and_neutral_basis(tmp_path):
    web, frames = _clip(tmp_path, [(165, -17, 14), None, (-70, 28, -10), (0, 0, 0)])
    frames[204]["players"][0]["sourceId"] = None
    result = head_directions(web, dict(reversed(frames.items())))
    assert set(result) == {(201, "p7"), (201, "b"), (203, "p7")}
    assert result[201, "p7"] == {
        "yaw": 165,
        "elevation": -17,
        "roll": 14,
        "screen_right_yaw": -30,
        "relative_yaw": -165,
    }
    assert result[201, "b"]["yaw"] == result[201, "b"]["elevation"] == 0
    part = head_directions(web, {203: frames[203]})
    assert part[203, "p7"] == result[203, "p7"]
    assert part[203, "p7"]["roll"] == -10
    assert part[203, "p7"]["elevation"] == 28


@pytest.mark.parametrize("elevation", [-90, 90])
def test_vertical_poles_keep_orientation_and_allow_missing_camera(tmp_path, elevation):
    web, frames = _clip(tmp_path, [(35, elevation, 20)])
    del frames[201]["camera"]
    result = head_directions(web, frames)[201, "p7"]
    assert result["screen_right_yaw"] is result["relative_yaw"] is None
    np.testing.assert_allclose(
        _orientation(result["yaw"], result["elevation"], result["roll"]),
        _orientation(35, elevation, 20),
        atol=1e-6,
    )


def test_missing_animation_and_actorless_legacy_clip(tmp_path):
    web, frames = _clip(tmp_path, [None])
    (web / "smplx_anim.bin").write_bytes(b"placeholder")
    assert head_directions(web, frames) == {}
    assert alerts(tmp_path) == []
    web, frames = _clip(tmp_path, [(12, 0, 0)])
    (web / "smplx_anim.bin").unlink()
    assert head_directions(web, frames) == {}
    assert alerts(web) == []


@pytest.mark.parametrize("reviewed", [False, True])
def test_contact_uses_source_id_and_legacy_or_reviewed_event(tmp_path, reviewed):
    web, _ = _clip(tmp_path, [(4, -38, 2)] * 7)
    if reviewed:
        _write(web / "visual_review.json", {"review": {"contacts": [[205, "p7", "leftToe"]]}})
    else:
        _write(
            tmp_path / "vlm_plan.json",
            {"kick_frames": [{"frame_id": 205}], "player_pose_overrides": {"p7": {"event_frame": 205}}},
        )
    (item,) = alerts(tmp_path)
    assert item["frame_id"] == 205 and item["id"] == "p7" and "俯仰" in item["reason"]
    _clip(tmp_path, [(4, -10, 2)] * 7)
    assert alerts(tmp_path) == []


def test_head_spikes_respect_rate_wrap_coverage_and_cuts(tmp_path):
    angles = [(179,), (-179,), (-150,), (-150,), None, (30,), (150,)]
    for fps in (50, 10):
        web, frames = _clip(tmp_path, angles, fps)
        frames[207]["cutBefore"] = True
        _write(web / "data.json", {"frames": list(frames.values()), "meta": {"fps": fps}})
        flags = alerts(web)
        if fps == 50:
            assert [a["frame_id"] for a in flags] == [203]
            assert "头颈" in flags[0]["reason"]
        else:
            assert flags == []


def test_limb_identity_needs_two_3d_pairs_and_ignores_root_motion(tmp_path):
    web, _ = _clip(tmp_path, [(0,)] * 4)
    motion = []
    for i in range(4):
        joints = {"pelvis": [i, 0, 1]}
        for side, direction in [("left", 1), ("right", -1)]:
            # A wrist crossing alone is harmless. Both legs swap at the last frame.
            for name, flip in [("Wrist", i >= 1), ("Elbow", False), ("Knee", i >= 3), ("Ankle", i >= 3)]:
                joints[side + name] = [i, (-0.25 if flip else 0.25) * direction, 0.6]
        motion.append({"frameId": 201 + i, "players": [{"id": "a", "joints": joints}]})
    _write(web / "motion.json", {"frames": motion})
    (flag,) = alerts(web)
    assert flag["frame_id"] == 204 and flag["id"] == "p7" and "双腿" in flag["reason"]


def test_long_tilt_is_one_review_request_without_modifying_predictions(tmp_path):
    web, _ = _clip(tmp_path, [(0, -60)] * 12 + [(0, -65)] + [(0, -59)] * 10)
    initial = {p.name: p.read_bytes() for p in web.iterdir()}
    (flag,) = alerts(tmp_path)
    assert flag["frame_id"] == 213 and set(flag) == {"frame_id", "id", "reason"}
    assert initial == {p.name: p.read_bytes() for p in web.iterdir()}
