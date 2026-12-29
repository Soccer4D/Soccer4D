"""Read-only gait review on exported poses, in metres and source frame IDs.

These checks select visual comparisons. A low moving foot need not be bearing weight,
and a projected crossing need not mean the two meshes intersect.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .review_diagnostics import _contacts

_KINDS = ("cross_step", "shin_side", "foot_slide", "wrist_knee", "toe_yaw", "leg_collision")
_SPECIAL = (
    "kick",
    "pass",
    "volley",
    "header",
    "dive",
    "save",
    "tackle",
    "slide",
    "jump",
    "fall",
    "celebrat",
    "gk_",
    "linesman_flag",
    "turn",
    "pivot",
    "扑救",
    "转身",
    "门将",
    "传球",
    "射门",
    "传射",
    "头球",
    "凌空",
    "铲球",
    "倒地",
    "跳跃",
    "庆祝",
    "持旗",
)


@dataclass
class _Sample:
    slot: int
    frame: int
    actor: str
    source: str
    joints: dict
    motion: bool
    special: str


def _read(path, warnings):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            return doc
    except (OSError, ValueError):
        pass
    warnings.append(f"无法读取 {path.name}")
    return {}


def _action(person):
    role = str(person.get("role", "")).lower()
    team = str(person.get("team", "")).lower()
    if role in {"goalkeeper", "gk"} or team.startswith("gk"):
        return "goalkeeper"
    if role == "staff" or team == "staff":
        return "staff"
    label = str(person.get("action", "")).lower()
    if any(word in label for word in _SPECIAL):
        return "special"
    return ""


def _players(frame):
    return {
        str(p["id"]): p for p in frame.get("players") or () if isinstance(p, dict) and p.get("id") is not None
    }


def _tracks(frames, motion, summary, cuts):
    """Track both kinds of identity. Interpolations have no original source ID."""
    tracks = []
    previous = {}
    last = shot = None
    for slot, frame in enumerate(frames):
        fid = frame.get("frameId") if isinstance(frame, dict) else None
        if not isinstance(fid, int):
            previous = {}
            continue
        pose = motion.get(fid, {})
        scene = frame.get("shotId", pose.get("shotId"))
        if last != fid - 1 or fid in cuts or frame.get("cutBefore") or pose.get("cutBefore") or scene != shot:
            previous = {}
        actors, poses = _players(frame), _players(pose)
        current = {}
        for actor in sorted(actors.keys() | poses.keys()):
            summary["actor_frames"] += 1
            a, p = actors.get(actor, {}), poses.get(actor, {})
            if any(
                row.get("sourceId", actor) is None
                or row.get("interpolated")
                or str(row.get("poseSource", "")).lower().startswith("interpolat")
                for row in (a, p)
            ):
                summary["interpolated"] += 1
                continue
            sid = str(a.get("sourceId", p.get("sourceId", actor)))
            if "sourceId" in p and str(p["sourceId"]) != sid:
                summary["conflicting_ids"] += 1
                continue
            summary["observed"] += 1
            joints = p.get("joints") or a.get("joints")
            if not isinstance(joints, dict) or not joints:
                continue
            summary["with_joints"] += 1
            key = actor, sid
            if key in previous:
                current[key] = previous[key]
            else:
                current[key] = []
                tracks.append(current[key])
            current[key].append(
                _Sample(slot, fid, actor, sid, joints, bool(p.get("joints")), _action(a) or _action(p))
            )
        previous, last, shot = current, fid, scene
    return tracks


def _points(track, name):
    xyz = np.full((len(track), 3), np.nan)
    for i, sample in enumerate(track):
        value = sample.joints.get(name)
        if isinstance(value, list) and len(value) == 3:
            try:
                xyz[i] = value
            except (ValueError, TypeError, OverflowError):
                pass
    xyz[~np.isfinite(xyz)] = np.nan
    return xyz


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _unit(x):
    return x / np.maximum(_norm(x)[..., None], 1e-8)


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def _straight(root, forward, valid, fps):
    """Both halves of the local trajectory must show consistent forward travel."""
    run = np.zeros(len(root), bool)
    travel = np.full_like(forward, np.nan)
    for lo, hi in _spans(valid):
        radius = min(max(1, round(0.15 * fps)), (hi - lo - 1) // 2)
        if not radius:
            continue
        start = np.clip(np.arange(lo, hi) - radius, lo, hi - 1 - 2 * radius)
        a = root[start + radius, :2] - root[start, :2]
        b = root[start + 2 * radius, :2] - root[start + radius, :2]
        speed = _norm(a + b) * fps / (2 * radius)
        travel[lo:hi] = _unit(a + b)
        run[lo:hi] = (
            (speed >= 2.5)
            & (speed <= 12)
            & (np.minimum(_norm(a), _norm(b)) * fps / radius >= 1.2)
            & (_dot(_unit(a), _unit(b)) >= math.cos(math.radians(25)))
            & (_dot(travel[lo:hi], forward[lo:hi]) >= math.cos(math.radians(40)))
        )
    return run, travel


def _phase(wrist, shoulder, knee, valid, fps):
    """Right-minus-left forward reach. Subtract shoulder yaw as a second check."""
    score = np.full(len(wrist), np.nan)
    radius = max(2, round(0.23 * fps))
    for lo, hi in _spans(valid & np.isfinite(wrist + shoulder + knee)):
        for i in range(lo, hi):
            window = slice(max(lo, i - radius), min(hi, i + radius + 1))
            rows = np.array([wrist[window], (wrist[window] - shoulder[window]), knee[window]])
            if rows.shape[1] < max(5, round(0.21 * fps)) or rows.std(axis=1).min() < 0.045:
                continue
            centered = _unit(rows - rows.mean(axis=1, keepdims=True))
            score[i] = min(centered[:2] @ centered[2])
    return score


def _slip(ankle, toe, valid, fps):
    """Measure translation shared by ankle and toe, ignoring isolated heel/toe rolls."""
    low = valid[:, None] & (toe[..., 2] <= 0.065) & (toe[..., 2] >= -0.03) & (ankle[..., 2] <= 0.17)
    da, dt = [np.diff(x[..., :2], axis=0) * fps for x in (ankle, toe)]
    speed = np.minimum(_norm(da), _norm(dt))
    speed[_dot(_unit(da), _unit(dt)) < 0.6] = 0
    speed[~(low[1:] & low[:-1])] = np.nan
    # A single fast step at lift-off is insufficient evidence for sliding.
    for column in speed.T:
        for lo, hi in _spans(column > 1.5):
            if hi - lo < max(2, math.ceil(0.06 * fps)):
                column[lo:hi] = 0
    return np.vstack((np.full((1, 2), np.nan), speed))


def _review_track(report, track, fps, contacts, collisions, releases):
    def pair(name):
        return np.stack([_points(track, side + name) for side in ("left", "right")], axis=1)

    root = _points(track, "pelvis")
    hip, knee, ankle, toe = [pair(name) for name in ("Hip", "Knee", "Ankle", "Toe")]
    shoulder, wrist = pair("Shoulder"), pair("Wrist")
    axis = hip[:, 1, :2] - hip[:, 0, :2]
    right = _unit(axis)
    forward = right[:, ::-1] * [-1, 1]
    action = np.array([s.special for s in track], dtype=object)
    neck = _points(track, "neck")
    prone = (root[:, 2] < 0.55) | (neck[:, 2] - root[:, 2] < 0.25)
    raised = np.all(wrist[..., 2] > shoulder[..., 2] + 0.06, axis=1)
    action[prone & (action == "")] = "low_pose"
    arm_free = np.zeros(len(track), bool)
    for row in releases:
        if row.get("id") != track[0].source:
            continue
        selected = [row["start"] <= s.frame <= row["end"] for s in track]
        if row["mode"] == "free_arms":
            arm_free[selected] = True
        else:
            action[selected] = "free"
    # A reviewed arm gesture can coexist with a normal stride.
    action[raised & ~arm_free & (action == "")] = "raised_arms"
    if fps:
        margin = round(0.12 * fps)
        for i, sample in enumerate(track):
            if (sample.frame, sample.source) in contacts:
                action[max(0, i - margin) : i + margin + 1] = "contact"
    ordinary = action == ""
    valid = ordinary & np.isfinite(root).all(1) & np.isfinite(ankle).all((1, 2)) & (_norm(axis) > 0.04)
    run, travel = _straight(root, forward, valid, fps)
    action[ordinary] = "other"
    action[run] = "straight_run"
    summary = report["summary"]
    summary["straight_run"] += int(run.sum())
    summary["special"] += int((~ordinary).sum())
    for lo, hi in _spans(run & [s.motion for s in track]):
        report["runs"].append({"id": track[lo].source, "start": track[lo].frame, "end": track[hi - 1].frame})

    def flag(kind, scores, threshold, describe):
        scores = np.asarray(scores)
        # For bilateral metrics use the worse side in each actor-frame.
        if scores.ndim == 1:
            scores = scores[:, None]
        values = np.where(np.isfinite(scores), scores, -np.inf)
        peaks = values.max(axis=1)
        bad = peaks > threshold
        stats = summary["by_kind"][kind]
        stats["eligible"] += int(np.isfinite(peaks).sum())
        stats["flagged"] += int(bad.sum())
        for lo, hi in _spans(bad):
            i = lo + int(peaks[lo:hi].argmax())
            s = track[i]
            side = "左右"[values[i].argmax()]
            # The mesh count is a number of face pairs, not a penetration depth.
            severity = 2 + math.log1p(peaks[i]) / 3 if kind == "leg_collision" else peaks[i] / threshold
            report["alerts"].append(
                {
                    "frame_id": s.frame,
                    "id": s.source,
                    "kind": kind,
                    "start": track[lo].frame,
                    "end": track[hi - 1].frame,
                    "samples": int(hi - lo),
                    "severity": round(float(severity), 4),
                    "action": action[i],
                    "reason": describe(float(peaks[i]), side),
                }
            )
            stats["intervals"] += 1

    mesh_hits = [collisions.get((s.slot, s.actor), np.nan) for s in track]
    flag("leg_collision", mesh_hits, 0, lambda v, _: f"小腿或鞋与对侧腿网格相交，涉及 {v:.0f} 对三角面")
    if not fps:
        return
    flag(
        "foot_slide",
        _slip(ankle, toe, ordinary, fps),
        1.5,
        lambda v, s: f"{s}脚踝和脚尖低位同向移动 {v:.1f} m/s，核查支撑滑步",
    )
    if not run.any():
        return

    gap = ankle[:, 0, :2] - ankle[:, 1, :2]
    path_right = travel[:, ::-1] * [1, -1]
    cross = np.minimum(_dot(gap, right), _dot(gap, path_right))
    flag(
        "cross_step",
        np.where(run, cross, np.nan),
        0.08,
        lambda v, _: f"直跑双踝在髋轴和跑向横轴均反序至少 {v * 100:.0f} cm",
    )
    shin = np.abs(_dot(ankle[..., :2] - knee[..., :2], right[:, None]))
    flag(
        "shin_side",
        np.where(run[:, None], shin, np.nan),
        0.20,
        lambda v, s: f"直跑{s}小腿横向偏移 {v * 100:.0f} cm，核对摆腿方向",
    )
    foot = toe - ankle
    facing = np.degrees(np.arccos(np.clip(_dot(_unit(foot[..., :2]), forward[:, None]), -1, 1)))
    readable = run[:, None] & (_norm(foot[..., :2]) >= 0.065) & (_norm(foot[..., :2]) >= _norm(foot) / 2)
    flag(
        "toe_yaw",
        np.where(readable, facing, np.nan),
        60,
        lambda v, s: f"直跑{s}脚尖相对骨盆正向偏转 {v:.0f}°",
    )
    wk, sh, kn = [_dot(x[:, 1, :2] - x[:, 0, :2], forward) for x in (wrist, shoulder, knee)]
    flag(
        "wrist_knee",
        _phase(wk, sh, kn, run & ~arm_free, fps),
        0.4,
        lambda v, _: f"直跑双腕与双膝同相摆动，相关系数 {v:.2f}，核对左右摆臂",
    )


def _leg_mesh(web):
    """Build the WebGL four-weight skinning basis for leg vertices only."""
    from .review_stride import pbr_vertices

    path = web / "smplx_pbr_mesh.bin"
    v, joints, weights, _ = pbr_vertices(path)
    raw = path.read_bytes()
    count = int(np.frombuffer(raw, "<u4", 1, 8)[0])
    triangles = np.frombuffer(raw, "<u2", 3 * count, 16 + 44 * len(v)).reshape(-1, 3)
    if not count or triangles.max() >= len(v):
        raise ValueError("Invalid mesh faces")
    dominant = joints[np.arange(len(v)), weights.argmax(1)]
    keep = np.isin(dominant, (1, 2, 4, 5, 7, 8, 10, 11)) & (weights.sum(1) > 0)
    index = np.cumsum(keep) - 1
    basis = np.zeros((keep.sum(), 22, 4))
    for channel in range(4):
        used = np.flatnonzero(keep & (weights[:, channel] > 0))
        basis[index[used], joints[used, channel]] += (
            np.c_[v[used], np.ones(len(used))] * weights[used, channel, None]
        )
    legs = []
    for side in (0, 1):
        # Ignore the joined shorts at the groin. Require at least one face
        # below the knee, and vertices of each face on a single limb.
        ids = (1 + side, 4 + side, 7 + side, 10 + side)
        faces = triangles[np.all((np.isin(dominant, ids) & keep)[triangles], axis=1)]
        lower = np.isin(dominant[faces], ids[1:]).all(1)
        if not len(faces):
            raise ValueError("Missing leg geometry")
        legs.append((index[faces], lower))
    return basis.reshape(-1, 88).T, legs


def _pierces(a, b):
    """Möller–Trumbore segment checks, excluding tangency at edges or vertices."""
    e1, e2 = b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]
    hit = np.zeros(len(a), bool)
    for i in range(3):
        d, s = a[:, (i + 1) % 3] - a[:, i], a[:, i] - b[:, 0]
        h, q = np.cross(d, e2), np.cross(s, e1)
        det = _dot(h, e1)
        det = np.where(np.abs(det) > 1e-13, det, np.nan)
        u, v, t = _dot(h, s) / det, _dot(q, d) / det, _dot(q, e2) / det
        eps = 1e-6
        hit |= (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)
    return hit


def _intersections(vertices, legs):
    from scipy.spatial import cKDTree

    (left, low_l), (right, low_r) = legs
    a, b = vertices[left], vertices[right]
    lower_a, upper_a = a.min(1), a.max(1)
    lower_b, upper_b = b.min(1), b.max(1)
    ia = np.flatnonzero(((lower_a <= upper_b.max(0)) & (upper_a >= lower_b.min(0))).all(1))
    ib = np.flatnonzero(((lower_b <= upper_a.max(0)) & (upper_b >= lower_a.min(0))).all(1))
    if not len(ia) or not len(ib):
        return 0
    # First bounding boxes, then sphere pairs, then exact triangle intersections.
    ca, cb = (lower_a + upper_a) / 2, (lower_b + upper_b) / 2
    ra, rb = _norm(upper_a - ca), _norm(upper_b - cb)
    candidates = cKDTree(ca[ia]).sparse_distance_matrix(
        cKDTree(cb[ib]), ra[ia].max() + rb[ib].max(), output_type="coo_matrix"
    )
    i, j = ia[candidates.row], ib[candidates.col]
    keep = (low_l[i] | low_r[j]) & (candidates.data <= ra[i] + rb[j])
    keep &= ((lower_a[i] <= upper_b[j]) & (upper_a[i] >= lower_b[j])).all(1)
    if not keep.any():
        return 0
    x, y = a[i[keep]], b[j[keep]]
    return int(np.count_nonzero(_pierces(x, y) | _pierces(y, x)))


_MESH_CTX = None


def _mesh_worker(batch):
    matrices, basis, legs = _MESH_CTX
    transform = matrices[[i for _, i in batch]].transpose(0, 2, 1, 3).reshape(-1, 88)
    vertices = (transform @ basis).reshape(-1, 3, basis.shape[1]).transpose(0, 2, 1)
    return [(key, _intersections(mesh, legs)) for (key, _), mesh in zip(batch, vertices)]


def _mesh_checks(web, frame_count, tracks):
    """Animation rows use playback slots and display IDs, even after source track linking."""
    global _MESH_CTX
    raw = (web / "smplx_anim.bin").read_bytes()
    n, total = map(int, np.frombuffer(raw, "<u4", 2))
    pos = 8 + 4 * (n + 1)
    start = pos + total + (-total) % 4
    if n != frame_count or len(raw) != start + total * 22 * 12 * 4:
        raise ValueError("Invalid animation length")
    offsets = np.frombuffer(raw, "<u4", n + 1, 8)
    if offsets[0] or offsets[-1] != total or (offsets[1:] < offsets[:-1]).any():
        raise ValueError("Invalid frame offsets")
    indices = np.frombuffer(raw, np.uint8, total, pos)
    matrices = np.frombuffer(raw, "<f4", offset=start).reshape(total, 22, 3, 4)
    props = json.loads((web / "players_appearance.json").read_text(encoding="utf-8"))["actors"]
    names = {a.get("actorIdx", i): str(a["id"]) for i, a in enumerate(props)}
    basis, legs = _leg_mesh(web)
    requested = {(s.slot, s.actor) for track in tracks for s in track}
    selected = []
    for slot in range(n):
        for i in range(offsets[slot], offsets[slot + 1]):
            key = slot, names.get(int(indices[i]))
            if key in requested and np.isfinite(matrices[i]).all():
                selected.append((key, i))
    if len(selected) >= 512:
        workers = min(16, max(2, (os.cpu_count() or 2) // 2))
        chunks = [selected[i : i + 256] for i in range(0, len(selected), 256)]
        _MESH_CTX = (matrices, basis, legs)
        try:
            if os.name == "posix" and threading.active_count() == 1:
                with ProcessPoolExecutor(
                    max_workers=min(workers, len(chunks)), mp_context=mp.get_context("fork")
                ) as pool:
                    parts = list(pool.map(_mesh_worker, chunks))
            else:
                with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
                    parts = list(pool.map(_mesh_worker, chunks))
            return {k: v for part in parts for k, v in part}
        finally:
            _MESH_CTX = None
    hits = {}
    for start in range(0, len(selected), 64):
        batch = selected[start : start + 64]
        transform = matrices[[i for _, i in batch]].transpose(0, 2, 1, 3).reshape(-1, 88)
        vertices = (transform @ basis).reshape(-1, 3, basis.shape[1]).transpose(0, 2, 1)
        for (key, _), mesh in zip(batch, vertices):
            hits[key] = _intersections(mesh, legs)
    return hits


def gait_report(web: Path, *, mesh=False) -> dict:
    """Return JSON-safe visual review candidates, leaving the replay untouched.

    Counts in by_kind refer to actor-frames with readable inputs. Each uninterrupted
    burst contributes one alert at its peak and inclusive source-frame endpoints.
    'runs' contains continuous observed straight running even when no alerts fired.
    Missing optional files reduce coverage. Mesh checks exclude interpolated rows.
    """
    web = Path(web)
    if (web / "web").is_dir():
        web /= "web"
    warnings = []
    data, motion = [_read(web / name, warnings) for name in ("data.json", "motion.json")]
    fps = None
    for doc in (data, motion):
        try:
            rate = float((doc.get("meta") or {}).get("fps"))
        except (ValueError, TypeError, OverflowError, AttributeError):
            continue
        if math.isfinite(rate) and rate > 0:
            fps = rate
            break
    if fps is None:
        warnings.append("缺少有效帧率，跳过步态时序检查")
    motion_frames = motion["frames"] if isinstance(motion.get("frames"), list) else []
    frames = data["frames"] if isinstance(data.get("frames"), list) else motion_frames
    poses = {
        f["frameId"]: f for f in motion_frames if isinstance(f, dict) and isinstance(f.get("frameId"), int)
    }
    summary = {
        "fps": fps,
        "frames": len(frames),
        "actor_frames": 0,
        "observed": 0,
        "interpolated": 0,
        "conflicting_ids": 0,
        "with_joints": 0,
        "straight_run": 0,
        "special": 0,
        "mesh_checked": 0,
        "mesh_requested": bool(mesh),
        "by_kind": {k: {"eligible": 0, "flagged": 0, "intervals": 0} for k in _KINDS},
    }
    report = {"summary": summary, "alerts": [], "runs": [], "warnings": warnings}
    source = web / "visual_review.json"
    review = _read(source, warnings) if source.is_file() else {}
    events = review.get("review")
    cuts = (events.get("cuts") or []) if isinstance(events, dict) else []
    edits = review.get("joints")
    gait = (edits.get("gait") or []) if isinstance(edits, dict) else []
    releases = [
        row
        for row in gait
        if isinstance(row, dict)
        and row.get("mode") in ("free", "free_arms")
        and isinstance(row.get("start"), int)
        and isinstance(row.get("end"), int)
    ]
    tracks = _tracks(frames, poses, summary, cuts)
    if not any("leftAnkle" in s.joints or "rightAnkle" in s.joints for track in tracks for s in track):
        warnings.append("缺少可用踝关节，常规步态检查覆盖不足")
    if summary["conflicting_ids"]:
        warnings.append("原始跟踪 ID 不一致，已跳过冲突帧")
    if not tracks:
        return report
    try:
        contacts = _contacts(web)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        warnings.append("无法读取触球事件，缺少该特殊动作标记")
        contacts = set()
    hits = {}
    if mesh:
        try:
            hits = _mesh_checks(web, len(frames), tracks)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError):
            warnings.append("PBR 网格、角色表或动画不可用，跳过腿部网格相交检查")
        summary["mesh_checked"] = len(hits)
        if len(hits) < summary["with_joints"]:
            warnings.append(f"可匹配 PBR 动画的人帧 {len(hits)}/{summary['with_joints']}")
    for track in tracks:
        _review_track(report, track, fps or 0.0, contacts, hits, releases)
    report["alerts"].sort(key=lambda a: (a["frame_id"], a["id"], a["kind"]))
    report["runs"].sort(key=lambda r: (r["start"], r["id"]))
    return report
