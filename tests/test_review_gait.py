"""Source IDs, gait timing and actual skinned mesh checks on small local exports."""

import json
import math
import struct

import numpy as np
import pytest

from soccer_recon.reconstruction.review_gait import gait_report


def _write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def _clip(path, n=20, fps=30, *, cross=False, low=False, same=False):
    data, motion = [], []
    for i in range(n):
        fid = 301 + i
        x = 5 * i / fps
        joints = {"pelvis": [x, 0, 1], "neck": [x, 0, 1.45]}
        for side, d in (("left", 1), ("right", -1)):
            stride = 0.18 * d * math.sin(2 * math.pi * 2.4 * i / fps)
            y = d * (-0.17 if cross else 0.1)
            joints[side + "Hip"] = [x, d * 0.08, 0.9]
            joints[side + "Knee"] = [x + stride, d * 0.09, 0.5]
            joints[side + "Ankle"] = [x, y, 0.1 if low else 0.25]
            joints[side + "Toe"] = [x + 0.13, y, 0.04 if low else 0.19]
            joints[side + "Shoulder"] = [x, d * 0.18, 1.4]
            joints[side + "Wrist"] = [x + stride * (1 if same else -1), d * 0.2, 1.1]
        data.append({"frameId": fid, "players": [{"id": "avatar", "sourceId": "p73"}]})
        motion.append({"frameId": fid, "players": [{"id": "avatar", "joints": joints}]})
    _write(path / "data.json", {"frames": data, "meta": {"fps": fps}})
    _write(path / "motion.json", {"frames": motion, "meta": {"fps": fps}})
    return data, motion


def _alerts(report, kind):
    return [a for a in report["alerts"] if a["kind"] == kind]


@pytest.mark.parametrize("fps", [12.5, 30, 60])
def test_clean_forward_run_has_coverage_without_alerts(tmp_path, fps):
    web = tmp_path / "web"
    web.mkdir()
    _clip(web, fps=fps)
    before = {p: p.read_bytes() for p in web.iterdir()}
    result = gait_report(tmp_path)
    assert not result["alerts"] and not result["warnings"]
    assert result["runs"] == [{"id": "p73", "start": 301, "end": 320}]
    assert result["summary"]["straight_run"] == 20
    assert before == {p: p.read_bytes() for p in web.iterdir()}
    json.dumps(result, allow_nan=False)


def test_crossing_peak_and_wrist_phase_use_the_original_track(tmp_path):
    _, motion = _clip(tmp_path, n=36, cross=True, same=True)
    j = motion[12]["players"][0]["joints"]
    j["leftAnkle"][1] = -0.29
    j["leftToe"] = [j["leftAnkle"][0] - 0.13, -0.29, 0.18]
    _write(tmp_path / "motion.json", {"frames": motion[::-1]})
    report = gait_report(tmp_path)
    (cross,) = _alerts(report, "cross_step")
    assert cross["id"] == "p73" and cross["frame_id"] == 313
    assert (cross["start"], cross["end"], cross["samples"]) == (301, 336, 36)
    assert cross["severity"] > 1 and cross["action"] == "straight_run"
    assert _alerts(report, "wrist_knee")
    assert _alerts(report, "shin_side")[0]["frame_id"] == 313
    assert _alerts(report, "toe_yaw")[0]["frame_id"] == 313
    assert report["summary"]["by_kind"]["cross_step"] == {"eligible": 36, "flagged": 36, "intervals": 1}


def test_interpolation_cuts_shot_and_identity_changes_split_bursts(tmp_path):
    data, motion = _clip(tmp_path, n=32, cross=True)
    data[4]["cutBefore"] = True
    for f in data[8:]:
        f["shotId"] = 1
    data[12]["players"][0]["sourceId"] = None
    motion[17]["players"][0]["poseSource"] = "interpolated"
    motion[22]["players"] = []
    for f in data[27:]:
        f["players"][0]["sourceId"] = "p84"
    _write(tmp_path / "data.json", {"frames": data, "meta": {"fps": 30}})
    _write(tmp_path / "motion.json", {"frames": motion})
    report = gait_report(tmp_path)
    assert report["summary"]["interpolated"] == 2
    expected = [(301, 304), (305, 308), (309, 312), (314, 317), (319, 322), (324, 327), (328, 332)]
    assert [(r["start"], r["end"]) for r in report["runs"]] == expected
    assert [(r["start"], r["end"]) for r in _alerts(report, "cross_step")] == expected
    assert report["runs"][-1]["id"] == "p84"


def test_same_source_id_on_two_playback_actors_splits_runs_and_alerts(tmp_path):
    data, motion = _clip(tmp_path, n=16, cross=True)
    for stream in (data, motion):
        for i, frame in enumerate(stream):
            frame["players"][0].update(id="first" if i < 8 else "second", sourceId="p73")
    _write(tmp_path / "data.json", {"frames": data, "meta": {"fps": 30}})
    _write(tmp_path / "motion.json", {"frames": motion})
    report = gait_report(tmp_path)
    for rows in (report["runs"], _alerts(report, "cross_step")):
        assert [(row["id"], row["start"], row["end"]) for row in rows] == [
            ("p73", 301, 308),
            ("p73", 309, 316),
        ]


def test_special_action_and_touch_do_not_get_straight_run_flags(tmp_path):
    _, motion = _clip(tmp_path, n=35, cross=True, low=True)
    for p in motion[:5]:
        p["players"][0]["action"] = "左脚凌空垫传"
    for p in motion[-5:]:
        p["players"][0]["role"] = "goalkeeper"
    for p in motion[5:8]:
        for name in ("leftWrist", "rightWrist"):
            p["players"][0]["joints"][name][2] = 1.8
    _write(tmp_path / "motion.json", {"frames": motion})
    _write(tmp_path / "visual_review.json", {"review": {"contacts": [[320, "p73", "rightToe"]]}})
    report = gait_report(tmp_path)
    assert report["summary"]["special"] == 5 + 3 + 9 + 5
    assert [(r["start"], r["end"]) for r in report["runs"]] == [(309, 315), (325, 330)]
    assert all(
        a["start"] >= 309 and a["end"] <= 330 and not a["start"] <= 320 <= a["end"] for a in report["alerts"]
    )


@pytest.mark.parametrize("fps", [15, 59.94])
def test_low_shoe_motion_needs_sustained_shared_translation(tmp_path, fps):
    _, motion = _clip(tmp_path, low=True, fps=fps)
    (slide,) = _alerts(gait_report(tmp_path), "foot_slide")
    assert slide["samples"] == 19 and "5.0" in slide["reason"]
    for f in motion:
        for key in ("leftToe", "rightToe"):
            f["players"][0]["joints"][key][0] = 0.2
    _write(tmp_path / "motion.json", {"frames": motion})
    assert not _alerts(gait_report(tmp_path), "foot_slide")


def test_incomplete_legacy_files_degrade_to_coverage_warnings(tmp_path):
    empty = gait_report(tmp_path, mesh=True)
    assert empty["warnings"] and empty["alerts"] == empty["runs"] == []
    _write(
        tmp_path / "data.json",
        {
            "frames": [
                {
                    "frameId": 1001,
                    "players": [
                        {
                            "id": "legacy",
                            "joints": {"pelvis": [0, 0, 1], "head": [0, 0, 1.6]},
                        }
                    ],
                }
            ],
            "meta": {"fps": "NaN"},
        },
    )
    (tmp_path / "smplx_anim.bin").write_bytes(b"old")
    report = gait_report(tmp_path, mesh=True)
    assert report["summary"]["mesh_checked"] == 0 and report["summary"]["fps"] is None
    assert not report["alerts"] and not report["runs"] and report["warnings"]
    json.dumps(report, allow_nan=False)


def _mesh(path):
    # One triangle on each shin. The right triangle pierces the left triangle
    # until the right knee matrix translates it beyond the other shin.
    v = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.25, 0.25, -1], [0.25, 0.25, 1], [0.25, 0.8, 1]], dtype="<f4"
    )
    j = np.zeros((len(v), 4), np.uint8)
    j[:3, 0], j[3:, 0] = 4, 5
    w = np.zeros_like(j)
    w[:, 0] = 255
    (path / "smplx_pbr_mesh.bin").write_bytes(
        struct.pack("<4sIII", b"PBRM", 6, 2, 1)
        + v.tobytes()
        + bytes(6 * 20)
        + j.tobytes()
        + w.tobytes()
        + bytes(6 * 4)
        + np.arange(6, dtype="<u2").tobytes()
    )
    _write(path / "players_appearance.json", {"actors": [{"actorIdx": 5, "id": "avatar"}]})
    transforms = np.zeros((4, 22, 3, 4), dtype="<f4")
    transforms[:, :, :, :3] = np.eye(3)
    transforms[1, 5, 0, 3] = 3
    (path / "smplx_anim.bin").write_bytes(
        struct.pack("<II", 5, 4)
        + np.array([0, 1, 1, 2, 3, 4], dtype="<u4").tobytes()
        + bytes([5] * 4)
        + transforms.tobytes()
    )


def test_pbr_uses_actual_skinned_triangles_and_playback_slots(tmp_path):
    data, motion = _clip(tmp_path, n=5)
    data[1]["players"] = motion[1]["players"] = []
    data[3]["players"][0]["sourceId"] = None
    for frame in motion:
        if frame["players"]:
            frame["players"][0]["role"] = "goalkeeper"
    data[-1]["frameId"] = motion[-1]["frameId"] = 309
    _write(tmp_path / "data.json", {"frames": data, "meta": {"fps": 25}})
    _write(tmp_path / "motion.json", {"frames": motion})
    _mesh(tmp_path)
    assert not gait_report(tmp_path)["alerts"]
    report = gait_report(tmp_path, mesh=True)
    assert report["summary"]["mesh_checked"] == 3
    assert [a["frame_id"] for a in _alerts(report, "leg_collision")] == [301, 309]
    assert all(a["action"] == "goalkeeper" and a["id"] == "p73" for a in report["alerts"])
    json.dumps(report, allow_nan=False)


def test_free_arms_keeps_leg_checks_and_manual_cuts_split_runs(tmp_path):
    _clip(tmp_path, n=36, cross=True, same=True)
    _write(
        tmp_path / "visual_review.json",
        {
            "review": {"cuts": [311]},
            "joints": {
                "gait": [
                    {"id": "p73", "start": 301, "end": 320, "mode": "free_arms"},
                    {"id": "p73", "start": 321, "end": 328, "mode": "free"},
                ]
            },
        },
    )
    result = gait_report(tmp_path)
    assert [(r["start"], r["end"]) for r in result["runs"]] == [(301, 310), (311, 320), (329, 336)]
    assert [a["start"] for a in _alerts(result, "cross_step")] == [301, 311, 329]
    assert all(a["start"] >= 329 for a in _alerts(result, "wrist_knee"))


def test_motion_only_legacy_ids_gaps_and_conflicts(tmp_path):
    data, motion = _clip(tmp_path, n=16, cross=True)
    (tmp_path / "data.json").unlink()
    del motion[7]
    _write(tmp_path / "motion.json", {"meta": {"fps": 30}, "frames": motion})
    result = gait_report(tmp_path)
    assert result["runs"] == [
        {"id": "avatar", "start": 301, "end": 307},
        {"id": "avatar", "start": 309, "end": 316},
    ]
    motion[3]["players"][0]["sourceId"] = "wrong"
    _write(tmp_path / "data.json", {"meta": {"fps": 30}, "frames": data})
    _write(tmp_path / "motion.json", {"frames": motion})
    result = gait_report(tmp_path)
    assert result["summary"]["conflicting_ids"] == 1 and result["warnings"]
    assert [r["id"] for r in result["runs"]] == ["p73"] * 3
    assert [r["start"] for r in result["runs"]] == [301, 305, 309]


def test_motion_with_no_valid_limb_data_does_not_fabricate_a_run(tmp_path):
    _, motion = _clip(tmp_path)
    for frame in motion:
        p = frame["players"][0]
        p["joints"] = {k: v for k, v in p["joints"].items() if k in ("pelvis", "leftHip", "rightHip")}
    _write(tmp_path / "motion.json", {"frames": motion})
    result = gait_report(tmp_path)
    assert result["warnings"] and result["alerts"] == [] and result["runs"] == []


def test_arm_gesture_release_preserves_straight_running_leg_evidence(tmp_path):
    _, motion = _clip(tmp_path, n=30, cross=True, same=True)
    for row in motion:
        for side in ("left", "right"):
            row["players"][0]["joints"][side + "Wrist"][2] = 1.8
    _write(tmp_path / "motion.json", {"frames": motion})
    _write(
        tmp_path / "visual_review.json",
        {
            "joints": {
                "gait": [
                    {"id": "p73", "start": 301, "end": 330, "mode": "free_arms"},
                ]
            }
        },
    )
    result = gait_report(tmp_path)
    assert not _alerts(result, "wrist_knee")
    assert _alerts(result, "cross_step")
    assert result["runs"] == [{"id": "p73", "start": 301, "end": 330}]
