"""Anatomical checks on the SMPL-X spine, independent of travel direction."""

import torch

_SPINE = (3, 6, 9)


def _reversed(local):
    a, b, c = _SPINE
    chest = local[:, a] @ local[:, b] @ local[:, c]
    # For a Y-axis twist after a swing, Rxx + Rzz = (1 + Ryy) cos(twist).
    # Only reseed near half-turns with a well defined shared up direction.
    up = chest[:, 1, 1]
    return (up > 0.5) & (chest[:, 0, 0] + chest[:, 2, 2] < -0.75 * (1 + up))


def guard_torso(native, previous):
    """Avoid starting at a stationary 180-degree twist in either rotation prior."""
    bad_native, bad_previous = _reversed(native), _reversed(previous)
    # Keep an intact spine when available. Preserve root, neck and limb measurements.
    fallback = torch.where(
        bad_previous[:, None, None, None],
        torch.eye(3, device=native.device, dtype=native.dtype),
        previous[:, _SPINE],
    )
    seed, prior = native.clone(), previous.clone()
    seed[bad_native, 3:10:3] = fallback[bad_native]
    prior[bad_previous, 3:10:3] = seed[bad_previous, 3:10:3]
    return seed, prior, int((bad_native | bad_previous).sum())


def torso_loss(global_rotations):
    """Softly resist axial twists past a quarter-turn, allowing dives and bends."""
    pelvis, chest = global_rotations[:, 0], global_rotations[:, 9]
    alignment = (pelvis * chest).sum(dim=1)
    # Leave the swing factor in place so that near-inverted bends have negligible cost.
    twist = (-alignment[:, 0] - alignment[:, 2]).relu()
    return (twist / 0.20).square().sum()
