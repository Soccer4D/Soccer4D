"""Batched reconstruction must preserve the per-frame geometry and file payloads."""

import cv2
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from soccer_recon.reconstruction import player_pose_engine as pose
from soccer_recon.reconstruction.export_bundle import _bone_quaternions, _row_norm
from soccer_recon.calibration.pitch_texture import _temporal_median
from soccer_recon.reconstruction.review_stride import leg_clearance_constants, leg_clearance_loss


def test_tracking_prefetch_keeps_full_images_and_exact_preview_bytes(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    records = []
    rng = np.random.default_rng(30)
    for i in range(15):
        name = f"{61 - i}.jpg"
        records.append({"image": name})
        assert cv2.imwrite(str(tmp_path / name), rng.integers(0, 256, (90, 160, 3), dtype=np.uint8))
    images = pose._track_images(tmp_path, records, frames)
    for row, image in zip(records, images, strict=True):
        source = cv2.imread(str(tmp_path / row["image"]))
        np.testing.assert_array_equal(image, source)
        preview = cv2.resize(source, (960, 540), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 82])
        assert ok and (frames / row["image"]).read_bytes() == jpg.tobytes()
    with pytest.raises(ValueError, match="Missing source image"):
        list(pose._track_images(tmp_path, records[:1] + [{"image": "missing.jpg"}], None))


@pytest.mark.parametrize("use_height", [False, True])
def test_batched_transforms_match_scalar_fk(use_height):
    rng = np.random.default_rng(700)
    n = 21
    rest = rng.normal(size=(22, 3))
    rest[0] = 0
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
    rot = Rotation.from_rotvec(rng.normal(size=(n * 22, 3))).as_matrix().reshape(n, 22, 3, 3)
    roots, bodies = rot[:, 0], rot[:, 1:]
    position = rng.normal(size=(n, 3))
    z = position[:, 2] if use_height else None
    points, transforms = pose._fk_world_sequence(roots, bodies, position[:, :2], rest, parents, 0.03, z)
    camera = pose._fk_sequence(roots, bodies, rest, parents, translations=position)
    for i in range(n):
        world, matrix = pose._fk_joints_world(
            roots[i], bodies[i], position[i, :2], rest, parents, 0.03, z[i] if use_height else None
        )
        expected = pose._fk_camera_joints_22(roots[i], bodies[i], position[i], rest, parents)
        np.testing.assert_array_equal(camera[i, :, :3, 3], expected)
        np.testing.assert_array_equal(points[i], world)
        np.testing.assert_array_equal(transforms[i], matrix)


def test_batched_smoothing_never_mixes_bones():
    vectors = np.random.default_rng(9).normal(size=(19 * 21, 3))
    rotations = Rotation.from_rotvec(vectors).as_matrix().reshape(19, 21, 3, 3)
    expected = np.stack([pose._geodesic_smooth_rot_seq(rotations[:, j]) for j in range(21)], axis=1)
    actual = pose._geodesic_smooth_rot_seq(rotations)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[[0, -1]], rotations[[0, -1]])


def test_glb_orientation_matches_scalar_quaternions_and_poles():
    vectors = np.random.default_rng(5).normal(size=(500, 3))
    vectors[:4] = [[0, 0, 1], [0, 0, -1], [0.001, 0, 1], [0.001, 0, -1]]
    lengths = _row_norm(vectors)
    expected = []
    for vector in vectors:
        u = vector / np.linalg.norm(vector)
        if u[2] > 0.99999:
            expected.append([0, 0, 0, 1])
        elif u[2] < -0.99999:
            expected.append([1, 0, 0, 0])
        else:
            q = np.array([-u[1], u[0], 0.0, 1.0 + u[2]])
            expected.append(q / np.linalg.norm(q))
    np.testing.assert_array_equal(_bone_quaternions(vectors, lengths), np.array(expected, np.float32))


def test_temporal_median_parallel_strips_and_last_partial_strip():
    n = np.full((713, 704), 4, np.uint8)
    samples = [np.full((*n.shape, 3), value, np.uint8) for value in (9, 200, 11, 250)]
    n[::64] = 3
    samples[-1][::64] = 255
    expected = np.full((*n.shape, 3), 105.5, np.float32)
    expected[::64] = 11
    np.testing.assert_array_equal(_temporal_median(samples, n), expected)


def test_cached_clearance_cost_and_gradient():
    j = torch.linspace(-0.05, 0.05, 4 * 22 * 3).reshape(4, 22, 3).requires_grad_()
    direct = leg_clearance_loss(j)
    cached = leg_clearance_loss(j, leg_clearance_constants(j))
    assert direct.item() == cached.item()
    expected, = torch.autograd.grad(direct, j)
    actual, = torch.autograd.grad(cached, j)
    assert torch.equal(actual, expected)
