"""Read-only pose checks for the original-camera review. Flags request visual inspection."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .prompts import pose_events


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source(player):
    # An explicit null denotes a gap filled by interpolation, not a source observation.
    return player.get("sourceId", player["id"])


def _head_rotations(web, frames):
    """Map (absolute frame, original track) to the world-space neck and head matrices."""
    anim = web / "smplx_anim.bin"
    appearance = web / "players_appearance.json"
    if not any(f.get("players") for f in frames.values()) or not anim.is_file() or not appearance.is_file():
        return {}
    actors = _read(appearance).get("actors", [])
    if not actors:
        return {}
    names = {a.get("actorIdx", i): a["id"] for i, a in enumerate(actors)}
    raw = anim.read_bytes()
    n, total = map(int, np.frombuffer(raw, "<u4", 2))
    start = 8 + 4 * (n + 1)
    matrix_start = start + (total + 3) // 4 * 4
    if len(raw) != matrix_start + total * 22 * 12 * 4:
        raise ValueError("Invalid SMPL-X animation length")
    offsets = np.frombuffer(raw, "<u4", n + 1, 8)
    if offsets[0] or offsets[-1] != total or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("Invalid SMPL-X frame offsets")
    ids = np.frombuffer(raw, np.uint8, total, start)
    mats = np.frombuffer(raw, "<f4", offset=matrix_start).reshape(total, 22, 3, 4)
    rotations = mats[:, [12, 15], :, :3]  # SMPL-X neck, head
    # The binary uses playback slots, including empty frames. A caller may request a subset.
    frame_ids = sorted(frames)
    if len(frame_ids) != n:
        frame_ids = [f["frameId"] for f in _read(web / "data.json")["frames"]]
        if len(frame_ids) != n:
            raise ValueError("Frame count differs between animation and data.json")
    result = {}
    for slot, fid in enumerate(frame_ids):
        if fid not in frames:
            continue
        source = {p["id"]: _source(p) for p in frames[fid].get("players", [])}
        for k in range(offsets[slot], offsets[slot + 1]):
            sid = source.get(names[int(ids[k])])
            if sid is not None:
                result[fid, sid] = rotations[k]
    return result


def _yaw(x, y):
    return math.degrees(math.atan2(y, x))


def _angles(head):
    # Inverse of apply_head_orientations: columns of R @ neutral.T are forward, left, up.
    left, up, forward = head.T
    horizontal = math.hypot(*forward[:2])
    elevation = _yaw(horizontal, forward[2])
    if horizontal < 1e-7:
        # At a vertical pole yaw and roll are coupled. Preserve the rotation with zero roll.
        return _yaw(left[1], -left[0]), elevation, 0.0
    return _yaw(*forward[:2]), elevation, _yaw(up[2], left[2])


def head_directions(web: Path, frames: dict[int, dict]) -> dict[tuple[int, str], dict]:
    """Head orientations in degrees by original track. Positive elevation points up.

    World yaw runs from +X towards +Y. Relative yaw subtracts the azimuth of image
    right (first camera row projected onto the pitch) and wraps to [-180, 180).
    These are pose estimates, not measurements of eye gaze.
    """
    right = {}
    for fid, frame in frames.items():
        camera = (frame.get("camera") or {}).get("R")
        if camera is not None and math.hypot(*camera[0][:2]) > 1e-7:
            right[fid] = round(_yaw(*camera[0][:2]), 2)
    result = {}
    for key, (_, head) in _head_rotations(Path(web), frames).items():
        yaw, elevation, roll = (round(a, 2) for a in _angles(head))
        screen = right.get(key[0])
        result[key] = {
            "yaw": yaw,
            "elevation": elevation,
            "roll": roll,
            "screen_right_yaw": screen,
            "relative_yaw": None if screen is None else round((yaw - screen + 180) % 360 - 180, 2),
        }
    return result


def _contacts(web):
    # Prefer the reviewed source IDs. Initial fits may have only a plan.
    review = web / "visual_review.json"
    if review.is_file():
        contacts = _read(review).get("review", {}).get("contacts", [])
        if contacts:
            return {(fid, sid) for fid, sid, _ in contacts}
    for path in (web / "vlm_plan.json", web.parent / "vlm_plan.json"):
        if path.is_file():
            plan = _read(path)
            kicks = {k["frame_id"] for k in plan.get("kick_frames", [])}
            return {
                (event["event_frame"], sid)
                for sid, events in plan.get("player_pose_overrides", {}).items()
                for event in pose_events(events)
                if event.get("event_frame") in kicks
            }
    return set()


def _jump(previous, current):
    # Rotation distance avoids Euler wraparound and gimbal-lock spikes.
    cosines = ((previous * current).sum(axis=(1, 2)) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, float(cosines.min())))))


def _limbs(joints):
    """Keep proximal and distal 3D points together to distinguish a swap from a crossing."""
    pairs = {}
    for group, names in (("臂", ("Elbow", "Wrist")), ("腿", ("Knee", "Ankle"))):
        points = [joints.get(side + joint) for side in ("left", "right") for joint in names]
        if all(pt is not None for pt in points) and joints.get("pelvis") is not None:
            pairs[group] = np.asarray(points).reshape(2, 2, 3) - joints["pelvis"]
    return pairs


def _swap(previous, current, fps):
    # Require both joint pairs to move implausibly far and to fit the opposite labels.
    same = np.sum((previous - current) ** 2, axis=(0, 2)) / 2
    flipped = np.sum((previous - current[::-1]) ** 2, axis=(0, 2)) / 2
    return np.all((same > max(0.12, 4 / fps) ** 2) & (flipped < 0.25 * same))


def alerts(replay: Path) -> list[dict]:
    """Pick representative source frames for review. Never change a pose or infer a correction."""
    web = Path(replay)
    if (web / "web").is_dir():
        web /= "web"
    data = _read(web / "data.json")
    frames = {f["frameId"]: f for f in data["frames"]}
    if not any(f.get("players") for f in frames.values()):
        return []
    fps = float(data["meta"]["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Pose checks require a positive frame rate")
    heads = _head_rotations(web, frames)
    contacts = _contacts(web)
    motion = web / "motion.json"
    people = {f["frameId"]: f["players"] for f in _read(motion)["frames"]} if motion.is_file() else {}
    candidates = []
    previous = {}
    last = None
    shot = 0
    for fid, frame in frames.items():
        if (
            last is None
            or fid != last + 1
            or frame.get("cutBefore")
            or frame.get("shotId") != frames[last].get("shotId")
        ):
            previous = {}
            shot += 1
        current = {}
        poses = {p["id"]: p["joints"] for p in people.get(fid, []) if p.get("joints")}
        for actor in frame.get("players", []):
            sid = _source(actor)
            if sid is None:
                continue
            identity = (sid, actor["id"])
            head = heads.get((fid, sid))
            limbs = _limbs(poses.get(actor["id"], actor.get("joints", {})))
            current[identity] = head, limbs
            old_head, old_limbs = previous.get(identity, (None, {}))
            if head is not None:
                elevation = _angles(head[1])[1]
                contact = (fid, sid) in contacts
                # Check smaller tilts at a known touch, where a few frames can change the action.
                if abs(elevation) >= (35 if contact else 55):
                    reason = ("触球时" if contact else "") + f"头部俯仰 {elevation:+.0f}°，核对侧脸与下巴"
                    candidates.append((shot, sid, fid, abs(elevation) + 60 * contact, reason))
                if old_head is not None:
                    angle = _jump(old_head, head)
                    if angle > max(20, 700 / fps):
                        reason = f"头颈在 {1000 / fps:.0f} ms 内转动 {angle:.0f}°，核对相邻帧"
                        candidates.append((shot, sid, fid, 50 + angle, reason))
            for side in old_limbs.keys() & limbs.keys():
                if _swap(old_limbs[side], limbs[side], fps):
                    candidates.append((shot, sid, fid, 100, f"双{side}左右疑似对调，核对前后帧"))
        previous, last = current, fid

    # Keep the strongest sample in each short burst and bound review load on crowded clips.
    groups = []
    for item in sorted(candidates):
        if groups and item[:2] == groups[-1][-1][:2] and item[2] - groups[-1][-1][2] <= 0.3 * fps:
            groups[-1].append(item)
        else:
            groups.append([item])
    ranked = sorted((max(g, key=lambda x: x[3]) for g in groups), key=lambda x: -x[3])
    limit = max(3, min(24, math.ceil(len(frames) / fps)))
    return [
        {"frame_id": fid, "id": sid, "reason": reason}
        for _, sid, fid, _, reason in sorted(ranked[:limit], key=lambda x: x[2])
    ]
