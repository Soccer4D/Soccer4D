"""Small synthetic inputs for the source-image review and replay export."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from soccer_recon.reconstruction.review_stride import motion_segments
from soccer_recon.reconstruction.visual_review import (
    _camera_cuts,
    _silhouette_limits,
    _silhouette_loss,
    apply_head_orientations,
    forward,
    identity_map,
    interpolate,
    prepare_ball,
    projection,
    time_neighbors,
)


def test_reviewed_head_wraps_yaw_and_shares_only_neck_twist():
    basis = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])
    rot = np.tile(basis, (4, 22, 1, 1))
    before = rot.copy()
    xyz = np.zeros((4, 22, 3))
    xyz[:, 15, 2] = 0.16
    lookup = {(k, "p1"): k - 20 for k in range(20, 23)}
    lookup[21, "p2"] = 3
    track = {"id": "p1", "keyframes": [[20, 170, 0, 0], [22, -170, 0, 0]]}
    apply_head_orientations(rot, xyz, lookup, {20}, [track])
    np.testing.assert_allclose(rot[1, 15, :, 2], [-1, 0, 0], atol=1e-8)
    np.testing.assert_allclose(rot[0, 12], Rotation.from_euler("z", 85, degrees=True).as_matrix() @ basis)
    np.testing.assert_allclose(rot[:, 12, :, 1] * 0.16, xyz[:, 15], atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(rot), 1)
    np.testing.assert_array_equal(rot[3], before[3])
    fixed = [j for j in range(22) if j not in (12, 15)]
    np.testing.assert_array_equal(rot[:, fixed], before[:, fixed])
    tilt = {"id": "p1", "keyframes": [[20, 0, -30, 0], [22, 0, 0, 0]]}
    apply_head_orientations(before, xyz, lookup, set(), [tilt])
    np.testing.assert_allclose(before[0, 15, :, 2], [np.sqrt(0.75), 0, -0.5], atol=1e-8)
    np.testing.assert_allclose(before[0, 12], basis)


def test_reviewed_head_requires_one_continuous_track():
    rot = np.tile(np.eye(3), (3, 22, 1, 1))
    xyz = np.zeros((3, 22, 3))
    track = {"id": "p1", "keyframes": [[22, 0, 0, 0], [24, 5, 0, 0]]}
    lookup = {(k, "p1"): k - 22 for k in range(22, 25)}
    with pytest.raises(ValueError, match="cut"):
        apply_head_orientations(rot, xyz, lookup, {23}, [track])
    with pytest.raises(ValueError, match="identity"):
        apply_head_orientations(rot, xyz, lookup, set(), [track], segments=np.array([0, 1, 1]))
    with pytest.raises(ValueError, match="axis"):
        apply_head_orientations(rot, xyz, lookup, set(), [track])
    del lookup[23, "p1"]
    with pytest.raises(ValueError, match="Missing"):
        apply_head_orientations(rot, xyz, lookup, set(), [track])
    track["keyframes"][0][2] = np.nan
    with pytest.raises(ValueError, match="keyframes"):
        apply_head_orientations(rot, xyz, lookup, set(), [track])


def test_silhouette_limits_only_penalize_protruding_samples():
    samples = [
        {"frame_id": 42, "id": "p1", "joint": "head", "xyxy_px": [0, 0, 5, 4], "local_offset_m": [0.1, 0, 0]},
        {"frame_id": 42, "id": "p1", "joint": "head", "xyxy_px": [0, 0, 5, 4]},
    ]
    limits = _silhouette_limits(samples, {(42, "p1"): 1}, "cpu")
    xyz = torch.tensor([0.02, 0.02, 1.0]).repeat(2, 22, 1).requires_grad_()
    rot = torch.eye(3).repeat(2, 22, 1, 1)
    rot[1, 15] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    k = torch.diag(torch.tensor([100.0, 100.0, 1.0])).repeat(2, 1, 1)
    cameras = (k, torch.zeros(2, 3), k, torch.zeros(2))
    loss = _silhouette_loss(xyz, rot, cameras, limits)
    assert loss.item() == pytest.approx((8 / 1.5) ** 2)
    loss.backward()
    assert xyz.grad[1, 15, 1] > 0 and not xyz.grad[0].any()
    samples[1]["behind_pelvis_m"] = 0.2
    hidden = _silhouette_limits(samples[1:], {(42, "p1"): 1}, "cpu")
    assert _silhouette_loss(xyz, rot, cameras, hidden).item() == pytest.approx(64)
    moved = xyz.detach().clone()
    moved[1, 15, 2] += 0.21
    assert _silhouette_loss(moved, rot, cameras, hidden).item() == 0
    samples[0]["xyxy_px"] = [5, 0, 1, 4]
    with pytest.raises(ValueError, match="bounds"):
        _silhouette_limits(samples, {(42, "p1"): 1}, "cpu")


def test_cut_can_swap_two_tracks_simultaneously():
    links = [
        {"from": "p1", "to": "p2", "frame_id": 35},
        {"from": "p2", "to": "p1", "frame_id": 35},
        {"from": "p1", "to": "p3", "frame_id": 36},
    ]
    pre, cut, after = identity_map([34, 35, 36], links)
    assert pre == {}
    assert cut == {"p2": "p1", "p1": "p2"}
    assert after["p3"] == "p2"


def test_smoothing_never_crosses_a_cut_or_absence():
    ids = ["A"] * 7 + ["B"] * 3
    times = [71, 72, 73, 74, 75, 76, 78, 71, 72, 73]
    np.testing.assert_array_equal(time_neighbors(ids, times, {74}), [[0, 1, 2], [3, 4, 5], [7, 8, 9]])


def test_linked_swap_breaks_smoothing_for_only_the_reassigned_tracks():
    actors = ["A", "B", "C"] * 5
    times = np.repeat(np.arange(71, 76), 3)
    links = [{"frame_id": 73, "from": "A", "to": "B"}, {"frame_id": 73, "from": "B", "to": "A"}]
    segments = motion_segments(actors, times, set(), links)
    np.testing.assert_array_equal(
        time_neighbors(segments, times, set()),
        [[2, 5, 8], [5, 8, 11], [6, 9, 12], [7, 10, 13], [8, 11, 14]],
    )


def test_source_shot_changes_and_reviewed_cuts_are_combined():
    frames = [
        {"frameId": 72, "shotId": 2},
        {"frameId": 73, "shotId": 2, "cutBefore": True},
        {"frameId": 74, "shotId": 3},
        {"frameId": 75, "shotId": 3},
        {"frameId": 76, "shotId": 3},
    ]
    assert _camera_cuts(frames, [76]) == {73, 74, 76}


def test_inference_and_observation_are_separate():
    frames = [
        {"frameId": k, "xyz": [2.0, 3.0, 1.0], "visualUv": [1.0, 2.0], "ballObservation": status}
        for k, status in enumerate(["offscreen", "visible", "offscreen", "visible", "offscreen"], 201)
    ]
    data = {"frames": frames}
    evidence = {"image_centres": [[202, 18, 42]], "unresolved": [204], "position_priors": [[203, 5, 6, 1]]}
    flight = {"frames": [{"frame_id": 201, "uv": None, "xyz": [0, 0, 4], "status": "estimated"}]}
    xyz, uv, source = prepare_ball(data, evidence, flight)
    assert source.tolist() == ["estimated", "image_review", "estimated", "estimated", "offscreen"]
    assert np.isnan(uv[[0, 2, 3, 4]]).all()
    np.testing.assert_array_equal(uv[1], [18, 42])
    np.testing.assert_array_equal(xyz[0], [0, 0, 4])
    np.testing.assert_array_equal(xyz[2], [5, 6, 1])
    assert frames[1]["visualUv"] == [1, 2]


def test_occlusion_preserves_articulated_lengths():
    rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    parents = np.array([-1, 0, 1])
    rotations = np.tile(np.eye(3), (2, 3, 1, 1))
    rotations[1, 1] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    roots = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    g, xyz = forward(
        torch.tensor(rotations), torch.tensor(roots), torch.tensor(rest - rest[parents]), parents
    )
    g, xyz = g.numpy(), xyz.numpy()
    r, j = interpolate((g[0], xyz[0]), (g[1], xyz[1]), 0.5, rest, parents)
    np.testing.assert_allclose(j[0], [0.5, 0, 0])
    np.testing.assert_allclose(np.linalg.norm(np.diff(j, axis=0), axis=1), [1, 1])
    np.testing.assert_allclose(np.linalg.det(r), np.ones(3))
    np.testing.assert_allclose(j[2] - j[1], [np.sqrt(0.5), np.sqrt(0.5), 0])


def test_distortion_uses_camera_relative_depth_and_intrinsics():
    k = torch.tensor([[[100.0, 0.0, 34.0], [0.0, 200.0, 82.0], [0.0, 0.0, 1.0]]])
    c = torch.tensor([[2.0, 2.0, 1.0]])
    world = torch.tensor([[[3.0, 2.0, 3.0]]])
    uv = projection(world, k, c, k, torch.tensor([0.2]))
    torch.testing.assert_close(uv, torch.tensor([[[86.5, 82.0]]]))
