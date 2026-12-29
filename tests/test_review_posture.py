"""The fitter should preserve a turn of the whole body and normal spine flexion."""

import torch
from scipy.spatial.transform import Rotation

from soccer_recon.reconstruction.review_posture import guard_torso, torso_loss


def rotation(axis, degrees):
    return torch.tensor(
        Rotation.from_euler(axis, degrees, degrees=True).as_matrix(),
        dtype=torch.float32,
    )


def neutral(n):
    return torch.eye(3).repeat(n, 22, 1, 1)


def test_reseed_only_reversed_spines_and_preserve_raw_measurements():
    native, previous = neutral(5), neutral(5)
    native[:, 0] = rotation("y", 180)
    native[:, 15] = rotation("y", 50)
    native[0, 3:10:3] = rotation("y", 60)
    previous[0, 6] = rotation("x", 18)
    previous[1, 9] = rotation("y", -175)
    native[1, 9] = rotation("y", 32)
    native[2, 3] = previous[2, 9] = rotation("y", 180)
    native[3, 3] = rotation("x", 145)
    native[4, 3] = rotation("y", 85)
    expected = native.clone()
    expected[0, 3:10:3] = previous[0, 3:10:3]
    expected[2, 3] = torch.eye(3)
    seed, prior, count = guard_torso(native, previous)
    assert count == 3
    torch.testing.assert_close(seed, expected)
    torch.testing.assert_close(prior[1:3, 3:10:3], seed[1:3, 3:10:3])
    torch.testing.assert_close(prior[3:], previous[3:])
    torch.testing.assert_close(native[0, 3], rotation("y", 60))
    torch.testing.assert_close(previous[1, 9], rotation("y", -175))


def test_torso_penalty_is_view_independent_and_differentiable():
    batch = neutral(4)
    batch[0, 9] = rotation("x", 150)
    batch[1, 9] = rotation("y", 75)
    batch[2] = rotation("y", 180)
    batch[3, 9] = rotation("y", -140)
    assert torso_loss(batch[:3]) == 0
    batch.requires_grad_()
    loss = torso_loss(batch)
    assert loss > 0
    torch.testing.assert_close(torso_loss(rotation("z", 63) @ batch), loss)
    loss.backward()
    assert torch.isfinite(batch.grad).all()
    assert batch.grad[3, 9].abs().sum() > 0
    assert guard_torso(neutral(0), neutral(0))[2] == 0
    assert torso_loss(neutral(0)) == 0
