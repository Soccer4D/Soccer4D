"""Soft motion constraints for the image review fitter, in field metres.

The source determines timing. The original 22-joint rig retains its motion
without a prescribed cadence. Slip follows the same boot vertices across
successive frames so the ankle can move during heel-to-toe roll.
"""

from __future__ import annotations

import itertools
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .prompts import pose_events


def pbr_vertices(path: Path):
    """Read the packed vertex attributes used by the WebGL PBR shader."""
    data = path.read_bytes()
    if len(data) < 16 or data[:4] != b"PBRM":
        raise ValueError("Expected a PBRM mesh")
    count = struct.unpack_from("<I", data, 4)[0]
    if not count or len(data) < 16 + count * 44:
        raise ValueError("Incomplete PBRM vertex attributes")
    vertices = np.frombuffer(data, "<f4", 3 * count, 16).reshape(count, 3)
    joints, weights, materials = (
        np.frombuffer(data, np.uint8, 4 * count, 16 + count * offset).reshape(count, 4)
        for offset in (32, 36, 40)
    )
    weights = weights.astype(np.float32)
    weights /= weights.sum(1, keepdims=True).clip(min=1)
    if np.any((joints >= 22) & (weights > 0)) or not np.isfinite(vertices).all():
        raise ValueError("Invalid PBRM joint or vertex")
    return vertices, joints, weights, materials


def _sole_basis(path, rest):
    """Sparse extrema of the actual shoes, expressed in bone-local coordinates."""
    vertices, joints, weights, materials = pbr_vertices(path)
    directions = np.array([(x, -1, z) for x in (-1, 0, 1) for z in (-3, -1, 0, 1, 3)])
    basis = np.zeros((2, len(directions), 22, 4), dtype=np.float32)
    for side in (0, 1):
        ids = np.flatnonzero((materials[:, 0] == 5) & np.isin(joints[:, 0], [7 + side, 10 + side]))
        if not len(ids):
            raise ValueError("PBRM template has no boot material for this leg")
        samples = ids[np.argmax(vertices[ids] @ directions.T, axis=0)]
        for i, v in enumerate(samples):
            for j, weight in zip(joints[v], weights[v]):
                if weight:
                    basis[side, i, j, :3] += weight * (vertices[v] - rest[j])
                    basis[side, i, j, 3] += weight
    return basis.reshape(-1, 88)


@dataclass
class Stride:
    forward: np.ndarray
    straight: np.ndarray
    arm: np.ndarray
    plant: np.ndarray
    swing: np.ndarray
    pairs: np.ndarray


def _unit(v):
    return v / np.maximum(1e-8, np.linalg.norm(v, axis=-1, keepdims=True))


def motion_segments(names, frames, cuts, links=()):
    """Give each uninterrupted source track a unique label in measurement order.

    A link reassigns its target at the indicated frame. Other players in the
    same shot keep their history, including when two targets swap at once.
    """
    names, frames = np.asarray(names), np.asarray(frames)
    order = np.lexsort((frames, names))
    actors, times = names[order], frames[order]
    starts = np.ones(len(order), bool)
    starts[1:] = (actors[1:] != actors[:-1]) | (np.diff(times) != 1) | np.isin(times[1:], list(cuts))
    changes = {(link["frame_id"], link["to"]) for link in links}
    if changes:
        starts |= np.fromiter(((t, actor) in changes for t, actor in zip(times, actors)), bool)
    segments = np.empty(len(order), int)
    segments[order] = np.cumsum(starts) - 1
    return segments


def stride_masks(
    names, frames, xyz, rotations, visible, fps, cuts, contacts, gait, *, overrides=None, segments=None
):
    """Detect stable forward travel. All keys are absolute frame IDs and original actor IDs."""
    names, frames, visible = np.asarray(names), np.asarray(frames), np.asarray(visible, bool)
    n = len(names)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("A positive fps is required for movement constraints")
    if segments is None:
        segments = motion_segments(names, frames, cuts)
    lookup = {(int(t), str(name)): i for i, (t, name) in enumerate(zip(frames, names))}
    facing = _unit(rotations[:, 0, :2, 2])
    forward = facing.copy()
    confidence = np.zeros(n)
    pairs = []
    special = np.zeros(n, bool)
    released = np.zeros(n, bool)
    annotated = np.zeros(n, bool)
    arm_free = np.zeros(n, bool)
    plant = np.zeros((n, 2), bool)
    swing = np.zeros_like(plant)
    radius = max(1, round(fps * 0.13))

    def span(name, start, end):
        return np.flatnonzero((names == name) & (frames >= start) & (frames <= end))

    def protect(mask, name, at, start=None, end=None):
        """Release only the actor and uninterrupted track containing the event."""
        if at is None and (start is None or end is None):
            return
        if at is not None:
            start = at - radius if start is None else start
            end = at + radius if end is None else end
        rows = span(name, start, end)
        if len(rows):
            anchor = lookup.get((at, name)) if at is not None else rows[np.argmin(frames[rows])]
            if anchor is not None:
                mask[rows[segments[rows] == segments[anchor]]] = True

    for t, name, _ in contacts:
        protect(special, name, t)
    for name, actions in (overrides or {}).items():
        for action in pose_events(actions):
            kind = action.get("action", "auto")
            window = action.get("event_frame"), action.get("start"), action.get("end")
            if kind not in ("auto", "run", "jog", "walk", "sprint", "referee_run", "linesman_flag"):
                protect(special, name, *window)
            if kind == "linesman_flag" or action.get("upper_body") not in (None, "natural", "upright"):
                protect(arm_free, name, *window)

    for row in gait:
        i = span(row["id"], row["start"], row["end"])
        mode = row["mode"]
        if mode in ("plant", "swing"):
            mask = plant if mode == "plant" else swing
            mask[i, ("left", "right").index(row["side"])] = True
        else:
            {"stride": annotated, "free": released, "free_arms": arm_free}[mode][i] = True

    # An observed plant may accompany a kick or span a failed mesh estimate.
    # Automatic directions need contiguous, visible, ordinary motion.
    order = np.lexsort((frames, segments))
    ordinary = visible & ~special & ~released
    for seq in np.split(order, np.flatnonzero(np.diff(segments[order])) + 1):
        pairs.extend(itertools.pairwise(seq))
        rows = seq[ordinary[seq]]
        for ids in np.split(rows, np.flatnonzero(np.diff(frames[rows]) != 1) + 1):
            if len(ids) < 2 * radius + 1:
                continue
            lo = np.clip(np.arange(len(ids)) - radius, 0, len(ids) - 2 * radius - 1)
            xy = xyz[ids, 0, :2]
            a = xy[lo + radius] - xy[lo]
            b = xy[lo + 2 * radius] - xy[lo + radius]
            speed = np.linalg.norm(a + b, axis=1) * fps / (2 * radius)
            direction = _unit(a + b)
            stable = (_unit(a) * _unit(b)).sum(1) > 0.90
            aligned = (facing[ids] * direction).sum(1) > 0.77
            upright = (xyz[ids, 0, 2] > 0.60) & (xyz[ids, 12, 2] - xyz[ids, 0, 2] > 0.32)
            moving = stable & aligned & upright & (speed < 11.5)
            confidence[ids] = moving * np.clip((speed - 1.35) / 1.5, 0, 1) * 0.65
            forward[ids[moving]] = direction[moving]

    confidence[annotated] = 1.0
    confidence[special | released] = 0.0
    # A celebration or a raised blocking arm invalidates reciprocal arm swing.
    arm_free |= (xyz[:, 20:22, 2] > xyz[:, 16:18, 2] + 0.06).any(1)
    arm = np.where(arm_free, 0, confidence)
    return Stride(forward, confidence, arm, plant, swing, np.asarray(pairs, int).reshape(-1, 2))


def leg_clearance_constants(like):
    """Create immutable indices and sphere radii once per fit, on the same device."""
    indices = like.new_tensor([1, 4, 7, 10, 2, 5, 8, 11], dtype=torch.long)
    radius = like.new_tensor([0.085, 0.078, 0.076, 0.069, 0.064, 0.055, 0.058, 0.063, 0.057])
    return indices, radius[:, None] + radius[None, :]


def leg_clearance_loss(j, constants=None):
    """Discourage interpenetration even during a save or kick, with no left/right ordering."""
    if len(j) == 0:
        return j.sum()
    indices, radii = constants if constants is not None else leg_clearance_constants(j)
    legs = j[:, indices].reshape(len(j), 2, 4, 3)
    hip, knee, ankle, toe = legs.unbind(2)
    points = torch.stack(
        (
            (hip + knee) * 0.5,
            hip * 0.2 + knee * 0.8,
            knee,
            knee * 0.75 + ankle * 0.25,
            (knee + ankle) * 0.5,
            knee * 0.25 + ankle * 0.75,
            ankle,
            (ankle + toe) * 0.5,
            toe,
        ),
        dim=2,
    )
    # Conservative sphere radii on the fixed adult template, in metres. Ignore
    # the joined shorts. Only the deepest overlap per actor contributes.
    gap = (points[:, 0, :, None] - points[:, 1, None, :]).norm(dim=-1)
    overlap = radii - gap
    return (overlap[:, 2:].amax((1, 2)).maximum(overlap[:, :, 2:].amax((1, 2))).relu() / 0.015).square().sum()


def build_stride_loss(base, measurements, ids, fps, cuts, contacts, pose, plan, device, *, segments=None):
    """Compile masks and skin weights once. Return a differentiable cost and ground mask."""
    rest = measurements["rest"]
    parents = measurements["parents"]
    rotations = measurements["prev_R"]
    xyz = np.zeros_like(rotations[..., 0])
    xyz[:, 0] = measurements["root"]
    for j, parent in enumerate(parents[1:], 1):
        xyz[:, j] = xyz[:, parent] + rotations[:, parent] @ (rest[j] - rest[parent])
    control = stride_masks(
        measurements["names"],
        ids,
        xyz,
        rotations,
        measurements["valid"],
        fps,
        cuts,
        contacts,
        pose.get("gait", ()),
        overrides=plan.get("player_pose_overrides"),
        segments=segments,
    )

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    active = (control.straight > 0) | control.plant.any(1) | control.swing.any(1)
    report = {
        "straight_samples": int((control.straight > 0).sum()),
        "arm_samples": int((control.arm > 0).sum()),
        "plant_feet": int(control.plant.sum()),
        "swing_feet": int(control.swing.sum()),
        "low_slow_pairs": 0,
    }
    if not active.any():
        return None, tensor(active), report
    direction = tensor(control.forward)
    left = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)
    sign = tensor([1, -1])
    straight, arm = tensor(control.straight), tensor(control.arm)
    plant, swing = tensor(control.plant), tensor(control.swing)
    u, v = torch.as_tensor(control.pairs, dtype=torch.long, device=device).T
    pinned = plant[u] * plant[v]
    ordinary = torch.minimum(straight[u], straight[v])[:, None] * (1 - swing[u]) * (1 - swing[v])
    basis = tensor(_sole_basis(base / "web/smplx_pbr_mesh.bin", rest))
    floor_mask = tensor(active)

    def skin(g, j):
        affine = torch.cat((g, j.unsqueeze(-1)), dim=-1).transpose(1, 2).reshape(len(j), 3, 88)
        return (affine @ basis.T).reshape(len(j), 3, 2, -1).permute(0, 2, 3, 1)

    def displacement(shoes):
        z = shoes[..., 2]
        patch = torch.softmax(-(z[u] + z[v]).detach() / 0.016, dim=-1)
        return ((shoes[u] - shoes[v])[..., :2] * patch.unsqueeze(-1)).sum(2)

    # Weakly preserve a low, slow boot seen in the initial motion. Otherwise a
    # sliding estimate can reduce its slip loss simply by lifting both feet.
    seed = skin(tensor(rotations), tensor(xyz))
    low = seed[..., 2].amin(-1) < 0.032
    stable = (displacement(seed).norm(dim=-1) * fps < 0.85) & low[u] & low[v]
    likely_support = ordinary * stable * (1 - pinned)
    report["low_slow_pairs"] = int((likely_support > 0).sum().item())

    def loss(g, j, local):
        # Use horizontal field coordinates independent of pelvic tilt and leg twist.
        planar = j[:, :, :2] - j[:, :1, :2]
        lateral = (planar * left[:, None]).sum(-1)
        knees = lateral[:, 4:6] * sign
        ankles = lateral[:, 7:9] * sign
        toes = lateral[:, 10:12] * sign
        # Soft inequalities leave room for individual step width and hip rotation.
        leg = ((0.042 - knees).relu() / 0.024).square()
        leg += ((0.022 - ankles).relu() / 0.022).square()
        # Allow natural toe-in up to the midline, with a softer limit than at the ankle.
        leg += ((-toes).relu() / 0.035).square()
        leg += ((ankles - 0.245).relu() / 0.05).square()
        leg += (((ankles - knees).abs() - 0.11).relu() / 0.03).square()
        # Knee flexion is around local X. Limit off-axis rotation and hyperextension.
        leg += ((0.985 - local[:, 4:6, 0, 0]).relu() / 0.025).square()
        leg += ((-0.02 - local[:, 4:6, 2, 1]).relu() / 0.06).square()
        leg += ((0.64 - local[:, 7:9, 0, 0]).relu() / 0.08).square()
        leg += ((0.63 - (g[:, 7:9, :2, 0] * left[:, None]).sum(-1)).relu() / 0.09).square()
        cost = (leg * straight[:, None]).sum()

        # Only cue the opposing arm if a leading knee is identifiable. Detach the
        # cue so arms cannot reverse the legs. No fixed swing curve or stride length.
        advance = (planar * direction[:, None]).sum(-1)
        lead = (advance[:, 4] - advance[:, 5]).detach()
        # A turning chest moves both the wrist and its shoulder in world space.
        reach = advance[:, 20:22] - advance[:, 16:18]
        drive = reach[:, 0] - reach[:, 1]
        cue = (lead.abs() - 0.065).clamp(0, 0.25)
        opposite = (cue * 0.65 + drive * lead.sign()).relu()
        cost = cost + ((opposite / 0.075).square() * arm * (cue / 0.09).clamp_max(1)).sum()

        # Skin both shoes. Penalise penetration, but never force either foot to
        # touch during a flight. Plant/swing labels come only from image review.
        shoes = skin(g, j)
        base_z = shoes[..., 2].amin(-1)
        cost = cost + ((base_z.clamp_max(0) / 0.005).square() * floor_mask[:, None]).sum()
        cost = cost + (((base_z - 0.004) / 0.010).square() * plant).sum()
        cost = cost + (((0.043 - base_z).relu() / 0.013).square() * swing).sum()
        flight = (base_z.amin(1) - 0.080).relu() / 0.035
        cost = cost + (flight.square() * straight * (1 - swing.amin(1))).sum()
        lift = ((base_z - 0.010).relu() / 0.020).square()
        cost = cost + (likely_support * (lift[u] + lift[v])).sum()
        # A low, moving shoe can either lift or slow down. A reviewed support
        # must stay planted even if its current estimate is above the grass.
        # Fade out by 5 cm. A fast foot in the air must have exactly zero
        # horizontal friction even at high frame rates.
        blend = ((0.050 - torch.maximum(base_z[u], base_z[v])) / 0.040).clamp(0, 1)
        close = blend.square() * (3 - 2 * blend)
        slip = (displacement(shoes) * (fps / 0.45)).square().sum(-1)
        cost = cost + (slip * (pinned + 0.10 * ordinary * close + 0.25 * likely_support)).sum()
        return cost

    return loss, floor_mask, report
