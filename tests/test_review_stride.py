"""Exercise the gait controls on synthetic motion, independent of saved clips."""

import struct

import numpy as np
import pytest
import torch

from soccer_recon.reconstruction.review_stride import (
    build_stride_loss,
    leg_clearance_loss,
    motion_segments,
    stride_masks,
)
from soccer_recon.reconstruction.visual_review import fit, forward, read, write


def _track(n=21, fps=30):
    # Facing along field +x, with the anatomical left on +y.
    axis = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rot = np.tile(axis, (n, 22, 1, 1))
    rest = np.zeros((22, 3))
    rest[[1, 4, 7, 10], 0] = 0.10
    rest[[2, 5, 8, 11], 0] = -0.10
    rest[1:3, 1] = -0.1
    rest[4:6, 1] = -0.5
    rest[7:9, 1] = -0.9
    rest[10:12, 1:] = [-0.95, 0.125]
    rest[12:, 1] = 0.43
    rest[15, 1] = 0.60
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
    root = np.zeros((n, 3))
    root[:, 0] = np.arange(n) * 3.8 / fps
    root[:, 2] = 1.004
    native = np.tile(np.eye(3), (n, 22, 1, 1))
    native[:, 0] = axis
    return {
        "rest": rest,
        "parents": parents,
        "prev_R": rot,
        "root": root,
        "valid": np.ones(n, bool),
        "names": np.full(n, "p7"),
        "native": native,
        "ix": np.arange(n),
    }


def _fk(a):
    off = a["rest"] - a["rest"][a["parents"]]
    local = torch.Tensor(a["native"])
    return (*forward(local, torch.Tensor(a["root"]), torch.Tensor(off), a["parents"]), local)


def _row(mode, side=None, start=30, end=31):
    row = {"id": "p7", "start": start, "end": end, "mode": mode}
    if side:
        row["side"] = side
    return row


@pytest.fixture
def base(tmp_path):
    (tmp_path / "web").mkdir()
    shoe = np.array([[s * 0.1, -1, z] for s in (1, -1) for z in (-0.07, 0.15)], dtype="<f4")
    joints = np.zeros((4, 4), np.uint8)
    joints[:, 0] = [7, 7, 8, 8]
    data = struct.pack("<4sIII", b"PBRM", 4, 0, 0) + shoe.tobytes() + bytes(4 * 20)
    data += joints.tobytes() + bytes([255, 0, 0, 0] * 4) + bytes([5, 0, 0, 0] * 4)
    (tmp_path / "web/smplx_pbr_mesh.bin").write_bytes(data)
    return tmp_path


def _cost(a, base, rows=(), fps=30, cuts=()):
    return build_stride_loss(base, a, a["ix"] + 30, fps, cuts, [], {"gait": rows}, {}, "cpu")


@pytest.mark.parametrize("fps", [25, 30, 50, 59.94])
def test_travel_and_exemptions_use_source_timing(fps):
    a = _track(101, fps)
    g, j, _ = _fk(a)
    j[2, 20, 2] += 0.3
    valid = a["valid"]
    valid[72] = False
    controls = stride_masks(
        a["names"],
        30 + a["ix"],
        j.numpy(),
        g.numpy(),
        valid,
        fps,
        {66},
        [(64, "p7", "rightToe")],
        [_row("free_arms"), _row("free", start=90, end=91)],
        overrides={"p7": [{"action": "gk_dive", "start": 50, "end": 51}]},
    )
    assert controls.straight[0] > 0 and not controls.arm[:3].any()
    assert controls.arm[3] > 0
    assert not controls.straight[[20, 21, 34, 35, 60, 61, 72]].any()
    assert controls.straight[36] > 0  # Foot contact before the cut is irrelevant.
    assert [35, 36] not in controls.pairs.tolist()
    assert controls.forward[45] == pytest.approx([1.0, 0.0])


def test_no_inferred_motion_across_short_tracks_occlusions_or_backward_travel(base):
    a = _track()
    a["root"][:, 0] *= -1
    assert _cost(a, base)[0] is None
    a["root"][:, 0] *= -1
    a["valid"][::5] = False
    assert _cost(a, base)[0] is None
    a["valid"][:] = True
    a["ix"][7:] += 2
    assert _cost(a, base, cuts={46})[0] is None


@pytest.mark.parametrize("is_contact", [True, False])
def test_contact_or_kick_before_a_link_does_not_release_the_next_actor(is_contact):
    a = _track(25)
    g, j, _ = _fk(a)
    frames = a["ix"] + 30
    links = [{"from": "p8", "to": "p7", "frame_id": 42}]
    segments = motion_segments(a["names"], frames, set(), links)
    controls = stride_masks(
        a["names"], frames, j.numpy(), g.numpy(), a["valid"], 30, set(),
        [(41, "p7", "leftToe")] if is_contact else [],
        [_row("stride", start=39, end=41), _row("plant", "right", start=39, end=41)],
        overrides={} if is_contact else {"p7": {"action": "kick_left", "event_frame": 41}},
        segments=segments,
    )
    assert not controls.straight[9:12].any()
    assert controls.plant[9:12, 1].all()
    assert (controls.straight[12:] > 0).all()
    assert [11, 12] not in controls.pairs.tolist()


def test_free_motion_does_not_contaminate_adjacent_inference_and_gestures_only_release_arms():
    a = _track(26)
    a["root"][12:14, 1] += 0.7
    g, j, _ = _fk(a)
    controls = stride_masks(
        a["names"], a["ix"] + 30, j.numpy(), g.numpy(), a["valid"], 30, set(), [],
        [_row("free", start=42, end=43)],
        overrides={"p7": [
            {"action": "sprint", "upper_body": "arms_out", "start": 30, "end": 31},
            {"role": "referee", "start": 44, "end": 55},
        ]},
    )
    np.testing.assert_array_equal(np.flatnonzero(controls.straight == 0), [12, 13])
    np.testing.assert_array_equal(np.flatnonzero(controls.arm == 0), [0, 1, 12, 13])


def test_separate_plants_on_either_side_of_a_link_do_not_lock_different_people(base):
    a = _track(2)
    g, j, local = _fk(a)
    rows = [_row("plant", "left", start=t, end=t) for t in (30, 31)]
    links = [{"from": "p8", "to": "p7", "frame_id": 31}]
    frames = a["ix"] + 30
    segments = motion_segments(a["names"], frames, set(), links)
    cost, _, _ = build_stride_loss(
        base, a, frames, 30, set(), [], {"gait": rows}, {}, "cpu", segments=segments
    )
    assert cost(g, j, local) < 1e-6
    assert _cost(a, base, rows)[0](g, j, local) > 1


def test_support_and_flight_are_distinct_and_cuts_stop_foot_lock(base):
    a = _track(2)
    g, j, local = _fk(a)
    rows = [_row("plant", "left"), _row("swing", "right"), _row("free")]
    loss, _, info = _cost(a, base, rows)
    assert info["plant_feet"] == info["swing_feet"] == 2 and not info["straight_samples"]
    slide = loss(g, j, local)
    j[:, 8, 2] += 0.1
    assert 0 < loss(g, j, local) < slide
    assert _cost(a, base, rows, cuts={31})[0](g, j, local) < 1e-6
    j[1, 7, 0] = j[0, 7, 0]
    assert loss(g, j, local) < 1e-6
    j[:, 7, 2] += 0.1
    assert loss(g, j, local) > 50


def test_crossed_knees_arm_phase_and_float_are_penalized_independently(base):
    a = _track(2)
    g, j, local = _fk(a)
    cost, _, _ = _cost(a, base, [_row("stride")])
    j[:, 7:9, 2] += 0.055  # A short flight is allowed.
    baseline = cost(g, j, local)
    assert baseline == 0
    crossed = j.clone()
    crossed[:, 7, 1] -= 0.36
    assert cost(g, crossed, local) > baseline + 100
    floating = j.clone()
    floating[:, 7:9, 2] += 0.25
    assert cost(g, floating, local) > baseline + 25
    j[:, 4, 0] += 0.22
    j[:, 20, 0] += 0.16
    same = cost(g, j, local)
    free, _, _ = _cost(a, base, [_row("stride"), _row("free_arms")])
    assert free(g, j, local) < same
    j[:, 20, 0] -= 0.32
    assert cost(g, j, local) == pytest.approx(free(g, j, local))


def test_toe_and_shoulder_relative_drive_are_scaled_and_local(base):
    a = _track(25)
    a["valid"][11] = False
    g, j, local = _fk(a)
    j[:, 7:9, 2] += 0.055
    rows = [
        _row("stride", start=30, end=30),
        _row("free", start=42, end=42),
        _row("free_arms", start=43, end=43),
    ]
    cost, _, _ = _cost(a, base, rows)
    assert cost(g, j, local) == 0
    # One 35 mm toe crossing and one 75 mm error relative to the opposite-arm cue.
    # Test the same pose with manual, inferred, hidden, released and arms-only masks.
    ids = [0, 1, 11, 12, 13]
    j[ids, 10, 1] = -0.035
    j[ids, 4, 0] += 0.165
    j[ids, 20, 0] += 0.010
    expected = 2 * (1 + 0.65) + 0.65
    assert cost(g, j, local).item() == pytest.approx(expected)
    j[:, [16, 20], 0] += 0.20
    j[:, [17, 21], 0] -= 0.08
    j.requires_grad_()
    loss = cost(g, j, local)
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert torch.isfinite(j.grad).all()
    assert j.grad[0, 10, 1] < 0 and j.grad[0, 20, 0] > 0
    assert not j.grad[11:13].any()
    assert j.grad[13, 10, 1] < 0 and not j.grad[13, 16:].any()
    assert not j.grad[:, 4:6, 0].any()  # The arm cue cannot drive a knee backwards.


def test_clearance_detects_boot_through_thigh_but_accepts_separation_in_depth():
    _, j, _ = _fk(_track(1))
    j[0, 8] = (j[0, 1] + j[0, 4]) * 0.5
    j[0, 8, 0] += 0.04
    j.requires_grad_()
    loss = leg_clearance_loss(j)
    assert loss > 10
    loss.backward()
    assert j.grad[0, 8, 0] < 0
    outside = j.detach().clone()
    outside[0, 8, 0] += 0.5
    assert leg_clearance_loss(outside) == 0


def test_support_hint_only_for_low_slow_pairs(base):
    a = _track(3)
    a["root"][1] = a["root"][0]
    _, _, info = _cost(a, base, [_row("stride", end=32), _row("swing", "left")])
    assert info["low_slow_pairs"] == 1


def _fit_inputs(base, a, rows):
    out = base / "solve"
    for name in ("pose_review", "qa", "work"):
        (out / name).mkdir(parents=True)
    n = len(a["ix"])
    np.savez(
        out / "work/measurements.npz",
        **a,
        sole=0.05,
        crop=np.zeros((n, 3)),
        pixels=np.zeros((n, 64, 2)),
        dt=np.zeros((n, 80, 80)),
        target=np.zeros((n, 22, 2)),
    )
    camera = {"K": np.diag([100.0, 100.0, 1.0]).tolist(), "R": np.eye(3).tolist(), "C": [0, 0, -5], "k1": 0.0}
    frames = [
        {"frameId": i, "xyz": [1, 0, 0.11], "ballObservation": "offscreen", "camera": camera}
        for i in range(30, 30 + n)
    ]
    write(base / "web/data.json", {"meta": {"fps": 30}, "frames": frames})
    write(base / "vlm_plan.json", {})
    write(out / "evidence.json", {"contacts": [], "image_centres": [], "cuts": [], "occlusion_order": []})
    write(out / "pose_review/review.json", {"annotations": [], "gait": rows})
    return out


def test_real_fitter_does_not_infer_a_stride_by_combining_short_tracks(base):
    a = _track(14)
    a["names"][0] = "p8"
    out = _fit_inputs(base, a, [])
    (out / "team").mkdir()
    write(out / "team/review.json", {"links": [{"from": "p8", "to": "p7", "frame_id": 37}]})
    fit(base, out, "cpu", 1)
    assert read(out / "qa/pose_fit.json")["stride"]["straight_samples"] == 0


def test_real_fitter_reduces_synthetic_support_slide_preserving_bones(base):
    a = _track(5)
    a["root"][:, 0] *= 0.65
    a["valid"][:] = False  # No inferred pose. Exercise explicit observations.
    rows = [_row("plant", "left", end=34), _row("swing", "right", end=34), _row("stride", end=34)]
    out = _fit_inputs(base, a, rows)
    fit(base, out, "cpu", 55)
    solution = np.load(out / "work/solution.npz")
    p = solution["xyz"]
    assert np.isfinite(p).all()
    assert np.ptp(p[:, 7, 0]) < np.ptp(a["root"][:, 0]) * 0.25
    assert np.mean(p[:, 8, 2] - p[:, 7, 2]) > 0.018
    np.testing.assert_allclose(np.linalg.norm(p[:, 4] - p[:, 7], axis=1), 0.4, atol=1e-5)
    assert read(out / "qa/pose_fit.json")["stride"]["straight_samples"] == 5
