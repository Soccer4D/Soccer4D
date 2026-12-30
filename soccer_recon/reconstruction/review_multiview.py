"""Batch side and rear WebGL close-ups for visual pose review."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from .review_images import _gait_observation, _playwright, _read, _source_id, _web, _webgl_workers

SIZE = 164  # Match the body crops in review_images._sequence_tile.
# WebGL's yaw points from the target towards the camera.
_VIEWS = {"side": (math.pi / 2, 0.09), "rear": (math.pi, 0.15)}


def _smooth(values, radius):
    # Replicate the endpoints of *this track*, never samples from another shot.
    kernel = np.arange(1, radius + 2, dtype=float)
    kernel = np.r_[kernel, kernel[-2::-1]]
    return np.convolve(np.pad(values, radius, mode="edge"), kernel / kernel.sum(), mode="valid")


def _heading(actor):
    if actor.get("heading") is not None:
        return float(actor["heading"])
    joints = actor.get("joints") or {}
    for joint in ("Shoulder", "Hip"):
        left, right = (joints.get(side + joint) for side in ("left", "right"))
        if left and right:
            dx, dy = left[0] - right[0], left[1] - right[1]
            if math.hypot(dx, dy) > 0.05:
                return math.atan2(-dx, dy)
    return 0.0


def _follow_angles(xy, headings, fps):
    """Prefer direction of travel in a run and body orientation when stationary."""
    radius = max(1, round(0.14 * fps))
    i = np.arange(len(xy))
    a, b = np.maximum(0, i - radius), np.minimum(len(xy) - 1, i + radius)
    velocity = (xy[b] - xy[a]) * (fps / np.maximum(1, b - a))[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    weight = np.clip((speed - 0.8) / 1.7, 0, 1)
    direction = np.arctan2(velocity[:, 1], velocity[:, 0])
    z = weight * np.exp(1j * direction) + (1 - weight) * np.exp(1j * headings)
    # Average unit vectors across the +/- pi seam. Limit orbit speed even for
    # an abrupt reversal, where averaging opposite directions is ill-conditioned.
    angles = np.angle(_smooth(z, radius))
    limit = math.radians(210) / fps
    for j in range(1, len(angles)):
        delta = math.remainder(angles[j] - angles[j - 1], math.tau)
        angles[j] = angles[j - 1] + max(-limit, min(limit, delta))
    return angles


def _cameras(players, fps):
    """Plan both views using the entire uninterrupted track, even for sparse requests."""
    joints = [p.get("joints") or {} for p in players]
    xy = np.array([(j.get("pelvis") or p["xy"])[:2] for p, j in zip(players, joints)], float)
    angles = _follow_angles(xy, np.array([_heading(p) for p in players]), fps)
    poses = [np.asarray(list(j.values()), float) for j in joints]
    # Keep ground context during jumps and lower the target for sliding saves.
    height = [max(0.38, (p[:, 2].max() + 0.12) / 2) if p.size else 0.9 for p in poses]
    z = _smooth(height, max(1, round(0.1 * fps)))
    targets = np.column_stack((xy, z))
    distance = np.full(len(players), 3.15)
    for i, pose in enumerate(poses):
        if not pose.size:
            continue
        # The viewer's square perspective camera has focal length 1.28 * width.
        # Fit the extremities at their actual depths, including room for boots.
        rel = pose - targets[i]
        for turn, pitch in _VIEWS.values():
            yaw = angles[i] + turn
            c, s = math.cos(yaw), math.sin(yaw)
            cp, sp = math.cos(pitch), math.sin(pitch)
            across = rel @ [-s, c, 0]
            up = rel @ [-sp * c, -sp * s, cp]
            depth = rel @ [cp * c, cp * s, sp]
            span = np.maximum(abs(across), abs(up)) + 0.16
            distance[i] = max(distance[i], float(np.max(depth + 2.8 * span)))
    # Ease changes in magnification in both directions without cropping a reach.
    for values in (distance, distance[::-1]):
        for i in range(1, len(values)):
            values[i] = max(values[i], values[i - 1] - 1.5 / fps)
    return [
        {"target": target.tolist(), "heading": float(yaw), "distance": float(d)}
        for target, yaw, d in zip(targets, angles, distance)
    ]


def _plan(web, keys):
    data = _read(web / "data.json")
    fps = float(data["meta"]["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Multiview review requires a positive frame rate")
    motion = {f["frameId"]: f["players"] for f in _read(web / "motion.json")["frames"]}
    wanted = {sid for _, sid in keys}
    runs = []
    active = {}
    last = None
    for frame in data["frames"]:
        fid = frame["frameId"]
        if (
            last is None
            or fid != last["frameId"] + 1
            or frame.get("cutBefore")
            or frame.get("shotId") != last.get("shotId")
        ):
            active.clear()
        last = frame
        current = {}
        for p in motion.get(fid, []):
            sid = _source_id(p)
            if sid not in wanted or not _gait_observation(p):
                continue
            if not ((p.get("joints") or {}).get("pelvis") or p.get("xy")):
                continue
            if sid in current:
                raise ValueError(f"Ambiguous source actor {sid} at frame {fid}")
            run = active.get(sid)
            if run is None or run[-1][1]["id"] != p["id"]:
                run = []
                runs.append(run)
            run.append((fid, p))
            current[sid] = run
        active = current

    by_key = {}
    for run in runs:
        sid = _source_id(run[0][1])
        if not any((fid, sid) in keys for fid, _ in run):
            continue
        cameras = _cameras([p for _, p in run], fps)
        for (fid, p), camera in zip(run, cameras):
            if (fid, sid) in keys:
                by_key[fid, sid] = dict(frame_id=fid, id=sid, actor=p["id"], **camera)
    for key in keys:
        if key not in by_key:
            raise ValueError(f"No motion for source actor {key[1]} at frame {key[0]}")
    return list(by_key.values())


def _view_paths(output, fid, sid):
    return {view: output / f"{fid}_{quote(sid, safe='')}_{view}.jpg" for view in _VIEWS}


def render_multiview(replay: Path, output: Path, jobs: list[dict], *, _stream=False) -> list[dict]:
    """Return 164×164 side and rear JPEG paths in request order.

    Each job specifies the original track id and absolute frame_id. The replay
    may be the review root or its web directory. A missing track is an error,
    never a reason to seek a nearby frame or substitute a different player.
    """
    if not jobs:
        return []
    keys = [(job["frame_id"], job["id"]) for job in jobs]
    for fid, sid in keys:
        if type(fid) is not int or not isinstance(sid, str) or not sid:
            raise ValueError("Expected an integer frame_id and a nonempty source id")
    web = _web(Path(replay)).resolve()
    plan = _plan(web, set(keys))
    output = Path(output)
    # Streaming writes atomically to an exclusive scratch directory. Public
    # captures instead stage the entire batch before replacing prior results.
    output.mkdir(parents=True, exist_ok=not _stream)
    node, env = _playwright()
    files = {key: _view_paths(output, *key) for key in keys}
    script = str(Path(__file__).with_suffix(".cjs"))
    workers = _webgl_workers(len(plan))
    with tempfile.TemporaryDirectory(dir=output) as temp:
        temp_root = Path(temp).resolve()

        def _run_shard(shard_idx: int, shard_plan: list[dict]) -> list[tuple[Path, dict]]:
            shard_dir = temp_root if workers <= 1 else temp_root / f"shard_{shard_idx}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            request = {
                "web": str(web),
                "output": str(shard_dir),
                "size": SIZE,
                "jobs": shard_plan,
                "views": _VIEWS,
            }
            if _stream:
                request["output"] = str(output.resolve())
                request["names"] = [
                    {k: p.name for k, p in files[job["frame_id"], job["id"]].items()} for job in shard_plan
                ]
            process = subprocess.run(
                [node, script],
                input=json.dumps(request, allow_nan=False),
                text=True,
                capture_output=True,
                env=env,
                timeout=90 + 10 * len(shard_plan),
                check=False,
            )
            if process.returncode:
                raise RuntimeError(f"Multiview WebGL review failed: {process.stderr.strip()}")
            return [(shard_dir, job) for job in shard_plan]

        if workers <= 1:
            shard_outputs = [_run_shard(0, plan)]
        else:
            # Balance crowded and empty views and finish earlier windows first.
            plan.sort(key=lambda job: (job["frame_id"], job["id"]))
            shards = [plan[i::workers] for i in range(workers)]
            with ThreadPoolExecutor(max_workers=len(shards)) as pool:
                shard_outputs = [f.result() for f in [pool.submit(_run_shard, k, s) for k, s in enumerate(shards)]]

        staged = {}
        to_check = []
        for shard_rows in shard_outputs:
            for i, (shard_dir, job) in enumerate(shard_rows):
                fid, sid = job["frame_id"], job["id"]
                for view in _VIEWS:
                    dest = files[fid, sid][view]
                    src = dest if _stream else shard_dir / f"{i}_{view}.jpg"
                    to_check.append((src, view, sid, fid))
                    if not _stream:
                        staged[src] = dest

        def _verify(item):
            src, view, sid, fid = item
            image = cv2.imread(str(src))
            if image is None or image.shape[:2] != (SIZE, SIZE):
                raise RuntimeError(f"Invalid {view} WebGL image for {sid} at frame {fid}")

        if len(to_check) >= 64:
            with ThreadPoolExecutor(max_workers=min(12, len(to_check))) as pool:
                list(pool.map(_verify, to_check))
        else:
            for item in to_check:
                _verify(item)
        for src, dest in staged.items():
            src.replace(dest)
    return [dict(frame_id=fid, id=sid, **files[fid, sid]) for fid, sid in keys]
