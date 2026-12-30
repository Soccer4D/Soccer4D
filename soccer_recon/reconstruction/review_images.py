"""Create the same source / WebGL review sheets for Chat and API reviewers.

The browser runs offline. Crops and proposals are for inspection, never additional
measurements. Pixel coordinates and actor IDs always refer to the initial solve.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import cv2
import numpy as np


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _web(folder):
    return folder / "web" if (folder / "web").is_dir() else folder


def _playwright():
    env = os.environ.copy()
    node = env.get("SOCCER_PLAYWRIGHT_NODE")
    if not node and not env.get("SOCCER_PLAYWRIGHT_PACKAGE"):
        pw = importlib.util.find_spec("playwright")
        if pw and pw.origin:
            folder = Path(pw.origin).parent / "driver"
            bundled = folder / ("node.exe" if os.name == "nt" else "node")
            if bundled.is_file() and (folder / "package").is_dir():
                node = str(bundled)
                env["SOCCER_PLAYWRIGHT_PACKAGE"] = str(folder / "package")
    node = node or shutil.which("node")
    if not node:
        raise RuntimeError(
            "Review requires Playwright + Chromium. Set SOCCER_PLAYWRIGHT_NODE and SOCCER_PLAYWRIGHT_PACKAGE."
        )
    return node, env


def _fast_tempdir(fallback: Path) -> Path:
    """Prefer RAM-backed /dev/shm for transient WebGL captures to avoid network-FS RPC overhead."""
    override = os.environ.get("SOCCER_TMPDIR", "").strip()
    if override:
        p = Path(override)
        if p.is_dir() and os.access(p, os.W_OK):
            return p
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free >= 2 * 1024**3:
                return shm
        except OSError:
            pass
    return fallback


def _webgl_workers(count: int, min_per_worker: int = 16) -> int:
    raw = os.environ.get("SOCCER_WEBGL_WORKERS", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        cap = int(raw)
    else:
        cap = min(12, max(1, (os.cpu_count() or 1) // 4))
    if count < 2 * min_per_worker:
        return 1
    return max(1, min(cap, count // min_per_worker))


def capture_frames(replay: Path, output: Path, ids: Sequence[int]):
    """Capture full-resolution original-camera frames without opening a local port."""
    node, env = _playwright()
    output.mkdir(parents=True, exist_ok=True)
    web_dir = str(_web(replay).resolve())
    out_dir = str(output.resolve())
    script = str(Path(__file__).with_name("review_capture.cjs"))
    id_list = list(ids)
    workers = _webgl_workers(len(id_list))

    def _run(chunk: list[int]):
        request = {"web": web_dir, "output": out_dir, "ids": chunk}
        process = subprocess.run(
            [node, script],
            check=False,
            input=json.dumps(request),
            text=True,
            capture_output=True,
            env=env,
            timeout=90 + len(chunk) * 10,
        )
        if process.returncode:
            raise RuntimeError(f"Local WebGL review failed: {process.stderr.strip()}")

    if workers <= 1:
        _run(id_list)
        return
    shards = [id_list[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        for fut in [pool.submit(_run, shard) for shard in shards]:
            fut.result()


def _windows(frames, size, frame_ids):
    if size <= 0:
        raise ValueError("frames_per_window must be positive")
    ids = list(frames)
    if frame_ids is not None:
        ids = sorted(set(frame_ids))
        if not ids or set(ids) - frames.keys():
            raise ValueError("Requested review frame IDs must be present in the source")
        size = min(size, 12)
    if not ids:
        raise ValueError("Cannot review an empty replay")
    return [ids[i : i + size] for i in range(0, len(ids), size)]


def _source_id(player):
    # A new sample filling an occlusion has no source ID at this frame.
    return player.get("sourceId", player["id"])


def _gait_observation(player):
    return (
        bool(_source_id(player))
        and not player.get("interpolated")
        and not str(player.get("poseSource", "")).lower().startswith("interpolat")
        and player.get("visible") is not False
    )


def _sample(ids, frames, kicks, fps):
    """Select comparison frames. All frames still receive source ball crops."""
    if len(ids) <= 8:
        return ids
    chosen = {ids[0], ids[-1]}
    hits = [i for i in ids if i in kicks]
    radius = max(1, round(0.06 * fps))
    for f in [*hits, *(j for i in hits for j in (i - radius, i + radius))]:
        if len(chosen) < 8 and f in ids:
            chosen.add(f)
    if len(chosen) < 8:
        chosen.add(max(ids, key=lambda i: frames[i].get("reprojectionError") or 0))
    while len(chosen) < 8:
        chosen.add(max(ids, key=lambda i: min(abs(i - s) for s in chosen)))
    # Include short tracks falling between comparison frames for the kit sheet.
    actors = {i: {_source_id(p) for p in frames[i]["players"] if p.get("box") and _source_id(p)} for i in ids}
    missing = set.union(*actors.values()) - set.union(*(actors[i] for i in chosen))
    while missing:
        extra = max(ids, key=lambda i: len(actors[i] & missing))
        chosen.add(extra)
        missing -= actors[extra]
    return sorted(chosen)


def _joints(actor, cam):
    names = list(actor.get("joints", {}))
    if not names:
        return {}
    xyz = np.array([actor["joints"][j] for j in names])
    q = (xyz - np.asarray(cam["C"])) @ np.asarray(cam["R"]).T
    xy = q[:, :2] / q[:, 2:].clip(0.25)
    k = np.asarray(cam["K"])
    uv = xy * (1 + cam.get("k1", 0.0) * (xy**2).sum(axis=1, keepdims=True)) * k.diagonal()[:2] + k[:2, 2]
    return {name: pt for name, pt, depth in zip(names, uv.round(1).tolist(), q[:, 2]) if depth > 0.25}


def _rect(size, center, width, aspect=1):
    sw, sh = size
    width = max(1, min(round(width), sw, int(sh * aspect)))
    height = max(1, min(sh, round(width / aspect)))
    x = int(np.clip(round(center[0] - width / 2), 0, sw - width))
    y = int(np.clip(round(center[1] - height / 2), 0, sh - height))
    return [x, y, width, height]


def _crop(image, rect, shape):
    x, y, w, h = rect
    return cv2.resize(
        image[y : y + h, x : x + w],
        shape,
        interpolation=cv2.INTER_AREA if w > shape[0] else cv2.INTER_CUBIC,
    )


def _tile_xy(uv, rect, shape):
    x, y, w, h = rect
    return round((uv[0] - x) * shape[0] / w), round((uv[1] - y) * shape[1] / h)


_BG = (32, 26, 15)
_LABEL = (224, 235, 234)
_LIME = (167, 235, 172)
_GOLD = (64, 224, 251)
_BLUE = (253, 168, 62)


def _pad(h, w):
    return np.full((h, w, 3), _BG, dtype=np.uint8)


def _text(img, text, xy=(5, 17), scale=0.45, color=_LABEL):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _grid(path, title, tiles, cols, *, strips=()):
    if not tiles:
        tiles = [_pad(72, 560)]
        _text(tiles[0], "No matching source actors in this sample.", (8, 38))
    h, w = tiles[0].shape[:2]
    cols = min(cols, len(tiles))
    width = max(690, (w + 7) * cols + 7)
    footer = 34 + (h + 7) * math.ceil(len(tiles) / cols)
    strip_h = 60
    strip_row = 22 + strip_h + 7
    canvas = _pad(footer + len(strips) * strip_row, width)
    _text(canvas, title, (8, 21), 0.53, _LIME)
    for i, tile in enumerate(tiles):
        x, y = 7 + (i % cols) * (w + 7), 34 + (i // cols) * (h + 7)
        canvas[y : y + h, x : x + w] = tile
    for i, (label, tex) in enumerate(strips):
        y = footer + i * strip_row
        _text(canvas, label, (8, y + 16), 0.48, _LIME)
        canvas[y + 22 : y + 22 + strip_h, 7:-7] = cv2.resize(
            tex, (width - 14, strip_h), interpolation=cv2.INTER_AREA
        )
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(path)


def _turf_edges(web):
    """The pitch runs from +Y to -Y. Include both sides of each touchline."""
    path = web / "pitch_rgb.jpg"
    turf = cv2.imread(str(path)) if path.is_file() else None
    if turf is None:
        return ()
    edge = max(1, round(0.1 * turf.shape[0]))
    return (("FAR (+Y)    /    turf edge", turf[:edge]), ("NEAR (-Y)    /    turf edge", turf[-edge:]))


def _comparison(source, render, f, width):
    h = round(width * source.shape[0] / source.shape[1])
    tile = _pad(h + 24, 2 * width + 4)
    tile[24:, :width] = cv2.resize(source, (width, h), interpolation=cv2.INTER_AREA)
    tile[24:, width + 4 :] = cv2.resize(render, (width, h), interpolation=cv2.INTER_AREA)
    _text(tile, f"f{f['frameId']}   {f['ballObservation']}")
    _text(tile, "WebGL", (width + 9, 17), color=_LIME)
    return tile


def _ball(source, f, shape):
    size = f["imageSize"]
    uv = f.get("reprojection")
    center = uv or f.get("visualUv") or np.array(size) / 2
    status = f["ballObservation"]
    width = size[0] * (0.45 if status == "offscreen" else 0.12)
    if uv is None and f.get("visualUv") is None:
        width = size[0]
    rect = _rect(size, center, width, shape[0] / shape[1])
    tile = _pad(shape[1] + 22, shape[0])
    tile[22:] = _crop(source, rect, shape)
    if uv:
        x, y = _tile_xy(uv, rect, shape)
        for dx in (-1, 1):
            cv2.line(tile[22:], (x + dx * 9, y), (x + dx * 16, y), _GOLD, 1, cv2.LINE_AA)
        for dy in (-1, 1):
            cv2.line(tile[22:], (x, y + dy * 9), (x, y + dy * 16), _GOLD, 1, cv2.LINE_AA)
    _text(
        tile, f"f{f['frameId']} {status[0].upper()}   {rect[0]},{rect[1]} +{rect[2]}x{rect[3]}", scale=0.395
    )
    return tile, [f["frameId"], *rect, *(uv or [None, None]), status]


def _actor_rect(size, p, scale=1.4):
    x, y, r, b = p["box"]
    return _rect(size, ((x + r) / 2, (y + b) / 2), max(b - y, r - x, 8) * scale)


def _actor_tile(source, render, p, fid, kit):
    rect = _actor_rect([source.shape[1], source.shape[0]], p, 1.16)
    tile = _pad(155, 268)
    tile[23:, :132] = _crop(source, rect, (132, 132))
    tile[23:, 136:] = _crop(render, rect, (132, 132))
    _text(tile, f"{_source_id(p)}    {kit}    f{fid}")
    return tile


def _focus(frame, people, used):
    """Order candidates by proximity in the source view, then vary ordinary running samples."""
    uv = frame.get("visualUv") or frame.get("reprojection")

    def cost(p):
        x, y, r, b = p["box"]
        if uv and frame["ballObservation"] != "offscreen":
            # Distance to the actor's box; use the lower torso for overlapping boxes.
            dx = max(x - uv[0], 0, uv[0] - r)
            dy = max(y - uv[1], 0, uv[1] - b)
            return math.hypot(dx, dy) + 0.15 * math.hypot(uv[0] - (x + r) / 2, uv[1] - (y + b * 2) / 3)
        return (1 + used.count(_source_id(p))) / max(b - y, 1)

    return sorted(people, key=cost)


def _skeleton(raw, points, rect):
    shape = raw.shape[1::-1]
    overlay = (0.72 * raw).astype(np.uint8)

    def draw(names, color):
        for j, k in itertools.pairwise(names):
            if j in points and k in points:
                a, b = [_tile_xy(points[n], rect, shape) for n in (j, k)]
                cv2.line(overlay, a, b, color, 2, cv2.LINE_AA)
                cv2.circle(overlay, b, 2, (60, 60, 250), -1, cv2.LINE_AA)

    for side, color in [("left", _GOLD), ("right", _BLUE)]:
        draw(["pelvis", side + "Hip", side + "Knee", side + "Ankle", side + "Toe"], color)
        draw(["neck", side + "Shoulder", side + "Elbow", side + "Wrist"], color)
    draw(["pelvis", "neck", "head"], _LABEL)
    return overlay


def _pose_tile(source, render, frame, p, kit):
    cam = frame["camera"]
    points = _joints(p, cam)
    rect = _actor_rect(frame["imageSize"], p, 1.55)
    size = 192
    shape = (size, size)
    raw = _crop(source, rect, shape)
    overlay = _skeleton(raw, points, rect)
    tile = _pad(size + 46, 3 * size + 48)
    labels = [raw, overlay, _crop(render, rect, shape)]
    for i, image in enumerate(labels):
        x = 36 + i * (size + 4)
        tile[24 : 24 + size, x : x + size] = image
    for offset in range(0, size, 32):
        u = round(rect[0] + rect[2] * offset / size)
        v = round(rect[1] + rect[3] * offset / size)
        _text(tile, str(u), (28 + offset, size + 40), 0.34)
        _text(tile, str(v), (0, 28 + offset), 0.34)
        cv2.line(tile, (36 + offset, size + 24), (36 + offset, size + 28), _LIME)
        cv2.line(tile, (30, 24 + offset), (35, 24 + offset), _LIME)
    depth = None
    pelvis = p.get("joints", {}).get("pelvis")
    if pelvis and frame.get("xyz") and frame.get("ballVisible", True):
        ray = np.array(pelvis) - cam["C"]
        depth = round(float((np.array(pelvis) - frame["xyz"]) @ (ray / max(np.linalg.norm(ray), 1.0e-8))), 3)
    f = frame["frameId"]
    sid = _source_id(p)
    _text(tile, f"f{f}   {sid}  {kit}     crop {rect[0]},{rect[1]} +{rect[2]}x{rect[3]}")
    if depth is not None:
        _text(tile, f"ball front {depth:+.2f} m", (445, 17), 0.43, _LIME)
    return tile, {
        "frame_id": f,
        "id": sid,
        "kit": kit,
        "crop": rect,
        "joints": points,
        "depth_to_ball_m": depth,
    }


def _pose_events(frames, plan, fps):
    """Include both sides of an action, stopping at source gaps and cuts."""
    from .prompts import pose_events

    events = {}
    shots = {}
    for fid, frame in frames.items():
        if (
            fid - 1 not in frames
            or frame.get("cutBefore")
            or frame.get("shotId") != frames[fid - 1].get("shotId")
        ):
            start = fid
        shots[fid] = start

    def around(sid, fid):
        if fid in frames:
            radius = max(1, round(0.08 * fps))
            for i in range(fid - radius, fid + radius + 1):
                if shots.get(i) == shots[fid]:
                    events.setdefault(i, set()).add(sid)

    for sid, actions in plan.get("player_pose_overrides", {}).items():
        for action in pose_events(actions):
            around(sid, action.get("event_frame"))
            if action.get("action", "").startswith(("gk_dive", "gk_save", "gk_catch")):
                start, end = action.get("start"), action.get("end")
                if start is not None and end is not None:
                    for fid in frames:
                        if start <= fid <= end:
                            events.setdefault(fid, set()).add(sid)
    for hit in plan.get("kick_frames", []):
        sid = hit.get("actor_id") or hit.get("player_id")
        if sid:
            around(sid, hit["frame_id"])
    return events


def _dense_subjects(ids, frames, motion, plan, focus, actor_ids, fps):
    """Keep source identities stable across windows. Never track through a camera cut."""
    events = _pose_events(frames, plan, fps)

    selected = {}
    previous = None
    last = None
    for fid in ids:
        f = frames[fid]
        if last != fid - 1 or f.get("cutBefore") or frames[last].get("shotId") != f.get("shotId"):
            previous = None
        last = fid
        size = f["imageSize"]
        seen = {}
        # Include visible detector boxes even when a pose was missing in the export.
        for p in [*f["players"], *motion[fid]]:
            sid = _source_id(p)
            if not sid:
                continue
            box = p.get("box")
            if not box:
                # An initial track can lose its detector box while the rig is still in view.
                points = list(_joints(p, f["camera"]).values())
                if len(points) < 2:
                    continue
                box = [*np.min(points, axis=0), *np.max(points, axis=0)]
            x, y, r, b = box
            if min(size[0], r) > max(0, x) and min(size[1], b) > max(0, y):
                seen[sid] = p
        if not seen:
            previous = None
            continue
        uv = f.get("visualUv") or f.get("reprojection")

        scores = {}
        for sid, p in seen.items():
            if not p.get("box"):
                scores[sid] = -1
                continue
            x, y, r, b = p["box"]
            scale = max(r - x, b - y, 1)
            score = scale / size[1] + (0.08 if (sid, p["id"]) == previous else 0)
            if uv and f["ballObservation"] != "offscreen":
                distance = math.hypot(max(x - uv[0], 0, uv[0] - r), max(y - uv[1], 0, uv[1] - b))
                score += max(0, 1 - distance / scale)
            scores[sid] = score

        forced = set(focus.get(fid, ())) | set(actor_ids or ())
        targets = (forced | events.get(fid, set())).intersection(seen)
        best = max(sorted(seen), key=scores.get)
        if not targets or (not forced and scores[best] >= 0.8):
            targets.add(best)
        previous = best, seen[best]["id"]
        selected[fid] = [seen[sid] for sid in sorted(targets)]
    return selected


def _sequence_tile(source, render, frame, p, kit, directions, sizes):
    """Keep the observed box and the whole projected pose, including boots and raised hands."""
    sid, fid = _source_id(p), frame["frameId"]
    size = frame["imageSize"]
    points = _joints(p, frame["camera"])
    extents = list(points.values())
    if p.get("box"):
        extents.extend([p["box"][:2], p["box"][2:]])
    corners = np.clip(extents, 0, size)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    span = max(12, float(max(hi - lo)))
    # Zoom out immediately to cover a new limb, zoom in gradually to avoid box jitter.
    identity = sid, p["id"], frame.get("shotId")
    last, old = sizes.get(identity, (None, 0))
    if last == fid - 1 and not frame.get("cutBefore"):
        span = max(span, 0.94 * old)
    sizes[identity] = fid, span
    center = (lo + hi) / 2
    side = math.ceil(max(max(hi - lo), min(1.32 * span, min(size))))
    rect = [round(v) - side // 2 for v in center] + [side, side]
    # A square wider than the source height needs padding, not a tighter crop.
    for axis in range(2):
        rect[axis] = int(np.clip(rect[axis], 0, max(0, size[axis] - side)))
    x, y, w, h = rect

    def body(image):
        crop = image[y : y + h, x : x + w]
        if crop.shape[:2] != (h, w):
            crop = cv2.copyMakeBorder(
                crop, 0, h - crop.shape[0], 0, w - crop.shape[1], cv2.BORDER_CONSTANT, value=_BG
            )
        return cv2.resize(crop, (164, 164), interpolation=cv2.INTER_AREA if side > 164 else cv2.INTER_CUBIC)

    head = points.get("head", [center[0], lo[1] + 0.1 * span])
    close = _rect(size, [head[0], head[1] + 0.04 * span], max(12, 0.52 * span), 104 / 81)
    raw = body(source)
    tile = _pad(188, 605)
    for i, image in enumerate((raw, _skeleton(raw, points, rect), body(render))):
        tile[24:, i * 167 : i * 167 + 164] = image
    tile[24:105, 501:] = _crop(source, close, (104, 81))
    tile[107:, 501:] = _crop(render, close, (104, 81))
    _text(tile, f"f{fid}   {sid}   {kit}", scale=0.49)
    angles = directions.get((fid, sid), {})
    if angles:
        _text(
            tile,
            "   ".join(f"{key} {angles[key]:+.0f}" for key in ("yaw", "elevation", "roll")),
            (239, 17),
            0.43,
            _LIME,
        )
    return tile, dict(frame_id=fid, id=sid, actor_id=p["id"], kit=kit, crop=rect, head_crop=close, **angles)


_GUIDE = {
    "comparison.jpg": "Rows show source and actual WebGL in the original camera. Advertising boards are omitted. Optional bottom strips show the +Y and -Y edges of the turf texture. Check for ghost players, doubled or misaligned lines and seams. Record scene issues with frame IDs in evidence.notes.",
    "pose.jpg": "Each group is source / projected skeleton / WebGL. Anatomical left yellow, right blue. Source edge ticks are native pixel coordinates. joints are model projections, not labels. depth_to_ball_m is positive when the ball is closer to the camera than the pelvis.",
    "ball.jpg": "All source crops in frame order. V/E/O = current visible/estimated/offscreen labels. Yellow brackets only mark the predicted projection. Look for missed balls away from these markers.",
    "actors.jpg": "Each pair shows the same crop in source / WebGL. IDs always refer to the initial tracks. Read shirt colours on the source side.",
    "coordinates": "Source pixels from top-left, x right and y down. For crop [x,y,w,h] and fractional position [a,b] inside the image excluding labels use u=x+w*a and v=y+h*b.",
    "balls": "[frame_id,x,y,w,h,predicted_u,predicted_v,status]",
    "actors": "[initial_actor_id,current_kit,first_seen,last_seen,example_frame]. A null example means there was no source box.",
    "all_contacts": "Initial plan hypotheses across all windows, with initial world positions. Confirm contact and height from the source.",
}


def _pack_window(
    base,
    output,
    cache,
    window_id,
    ids,
    samples,
    frames,
    motion,
    kits,
    fps,
    contacts,
    bounces,
    actor_ids,
    turf_edges,
    sequence,
    directions,
    focus,
    gait_tiles=None,
):
    folder = output / f"window_{window_id:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    size = frames[ids[0]]["imageSize"]
    overview, pose, ball, actors = [], [], [], []
    rows, poses = [], []
    sequence_rows, page, extra_images = [], [], []
    sizes = {}
    gait_sizes = {}

    def flush_page():
        number = len(extra_images) + 1
        path = folder / f"pose_sequence_{number:02d}.jpg"
        _grid(
            path,
            f"{number + 4:02d}   SOURCE   /   PROJECTED JOINTS   /   WEBGL     +    HEAD: source above WebGL    |    left yellow, right blue",
            page,
            3,
        )
        extra_images.append(path)
        for item in sequence_rows[-len(page) :]:
            item["page"] = path.name
        page.clear()

    actor_list = {}
    examples = {}
    for fid in ids:
        for p in motion[fid]:
            sid = _source_id(p)
            if sid is None:
                continue
            kit = kits.get(p["id"], p["team"])
            key = (sid, kit)
            actor_list.setdefault(key, [sid, kit, fid, fid, None])[3] = fid
            if fid in samples and p.get("box"):
                x, y, r, b = p["box"]
                score = (b - y) * (r - x)
                if key not in examples or score > examples[key][0]:
                    examples[key] = (score, fid, p)
                    actor_list[key][4] = fid
    galleries = {}
    for (sid, kit), (_, fid, p) in examples.items():
        galleries.setdefault(fid, []).append((kit, p))
    shape = (304, 171) if len(ids) <= 24 else (220, 124)
    used = []
    for fid in ids:
        frame = frames[fid]
        path = base / "raw_jsons" / Path(frame["image"]).name
        source = cv2.imread(str(path))
        if source is None or list(source.shape[1::-1]) != size:
            raise ValueError(f"Missing source image or inconsistent resolution at {path}")
        tile, row = _ball(source, frame, shape)
        rows.append(row)
        ball.append(tile)
        subjects = sequence.get(fid, ()) if sequence is not None else ()
        if fid not in samples and not subjects:
            continue
        rendered = cv2.imread(str(cache / f"{fid}.jpg"))
        if rendered is None or rendered.shape != source.shape:
            raise ValueError(f"Missing or misaligned WebGL image for frame {fid}")
        if frame.get("cutBefore"):
            sizes.clear()
        for p in subjects:
            tile, row = _sequence_tile(
                source, rendered, frame, p, kits.get(p["id"], p.get("team", "unknown")), directions, sizes
            )
            page.append(tile)
            sequence_rows.append(row)
            sid = _source_id(p)
            if gait_tiles is not None and (fid, sid) in gait_tiles:
                # The gait strip has its own sequence (including gaps and labels).
                # Build it while both full-resolution JPEGs are already decoded.
                actor = next(a for a in motion[fid] if _source_id(a) == sid)
                strip, _ = _sequence_tile(
                    source, rendered, frame, actor, actor.get("team", ""), {}, gait_sizes
                )
                gait_tiles[fid, sid] = strip[:, :501]
            if len(page) == 30:
                flush_page()
        if fid not in samples:
            continue
        overview.append(
            _comparison(
                source, rendered, frame, min(620, max(240, int(1640 * size[0] / size[1] / len(samples))))
            )
        )
        for kit, p in galleries.get(fid, []):
            actors.append(_actor_tile(source, rendered, p, fid, kit))
        people = [p for p in motion[fid] if _source_id(p) and p.get("box")]
        ordered = _focus(frame, people, used)
        if actor_ids:
            targets = [p for p in ordered if _source_id(p) in actor_ids]
        else:
            targets = ordered[: 2 if len(samples) <= 6 else 1]
        for p in targets:
            used.append(_source_id(p))
            tile, row = _pose_tile(source, rendered, frame, p, kits.get(p["id"], p["team"]))
            pose.append(tile)
            poses.append(row)
    if page:
        flush_page()
    images = [folder / k for k in ("comparison.jpg", "pose.jpg", "ball.jpg", "actors.jpg")]
    _grid(images[0], "01   SOURCE    /    WEBGL     +     original camera", overview, 1, strips=turf_edges)
    _grid(
        images[1],
        "02   SOURCE    /    PROJECTED JOINTS    /    WEBGL       left yellow   +   right blue",
        pose,
        2,
    )
    _grid(
        images[2],
        "03   BALL SEARCH     V visible   E estimated   O offscreen    +    yellow ticks = model",
        ball,
        4 if len(ids) <= 24 else 7,
    )
    _grid(images[3], "04   TRACKS     source   /   WebGL     +     original ID and current kit", actors, 5)
    brief = {
        "window_id": window_id,
        "source_size": size,
        "fps": fps,
        "frame_range": [ids[0], ids[-1]],
        "sampled_frames": samples,
        "cuts": [
            i
            for i in range(ids[0], ids[-1] + 1)
            if i in frames
            and (
                frames[i].get("cutBefore")
                or (i - 1 in frames and frames[i].get("shotId") != frames[i - 1].get("shotId"))
            )
        ],
        "kicks": [c["frame_id"] for c in contacts if c["frame_id"] in ids],
        "bounces": [i for i in bounces if i in ids],
        "all_contacts": contacts,
        "guide": _GUIDE,
        "poses": poses,
        "balls": rows,
        "actors": list(actor_list.values()),
    }
    if sequence is not None:
        brief["pose_sequence"] = sequence_rows
        if extra_images:
            images.extend(extra_images)
            brief["guide"] = dict(
                _GUIDE,
                pose_sequence=(
                    "Row-major pages in page order. Each group shows full source, projected skeleton "
                    "(anatomical left yellow, right blue), WebGL, then a head pair (source above WebGL). "
                    "Use id for review replies. A change in playback actor_id splits an identity track. "
                    "crop and head_crop use native pixels. Angles in degrees are model estimates. "
                    "Compare head yaw to screen_right_yaw, elevation (+up) and roll with the source."
                ),
            )
        missing = [
            [fid, sid]
            for fid in ids
            for sid in sorted(set(focus.get(fid, ())) - {_source_id(p) for p in sequence.get(fid, ())})
        ]
        if missing:
            brief["unshown_targets"] = missing
    (folder / "brief.json").write_text(
        json.dumps(brief, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8"
    )
    return {"window_id": window_id, "frame_ids": ids, "images": images, "brief": brief}


def _gait_jobs(windows, frames, motion, focus, report, fps, actors):
    """Keep requested subjects or two short bursts and the leading alert peaks per window."""
    # Key on the source actor. A presentation track can bridge interpolated gaps.
    valid = {
        (t, _source_id(p)): p
        for t in frames
        for p in motion[t]
        if _gait_observation(p) and (p.get("joints") or {}).get("pelvis") is not None
    }
    # Recheck edits even when a previous peak disappeared after fitting.
    reviewed = {
        (t, row["id"])
        for row in report.get("reviewed_intervals", ())
        for t in range(row["start"], row["end"] + 1)
    }
    radius = max(2, round(0.31 * fps))
    jobs = set()
    for ids in windows:
        allowed = set(ids)
        # Include ordinary running even in a window without any flagged problems.
        spans = []
        for row in [*report.get("alerts", ()), *report.get("runs", ())]:
            name = row["id"]
            start, end = max(ids[0], row["start"]), min(ids[-1], row["end"])
            if start > end:
                continue
            peak = row.get("frame_id", (start + end) // 2)
            center = max(start, min(peak, end))
            if center not in allowed or (center, name) not in valid:
                continue
            weight = row.get("severity", 0.0)
            priority = (name in focus.get(center, ()), weight, min(end - start, 2 * radius))
            spans.append((priority, center, name))
        chosen = {(t, name) for t in ids for name in actors if (t, name) in valid}
        chosen.update(key for key in reviewed if key[0] in allowed and key in valid)
        picked = set()
        for _, center, name in sorted(spans, reverse=True):
            if actors or len(picked) >= 2:
                break
            identity = name, valid[center, name]["id"]
            if identity in picked:
                continue
            picked.add(identity)
            chosen.add((center, name))
            for sign in (-1, 1):
                for k in range(1, radius + 1):
                    t = center + sign * k
                    if t not in allowed or (t, name) not in valid:
                        break
                    prev = t - sign
                    if frames[max(prev, t)].get("cutBefore") or frames[t].get("shotId") != frames[prev].get(
                        "shotId"
                    ):
                        break
                    if valid[t, name]["id"] != valid[prev, name]["id"]:
                        break
                    chosen.add((t, name))
        # Also show peaks for other actors. Keep the prompt and extra view
        # budget bounded even if the initial solve has hundreds of warnings.
        peaks = sorted((row for row in spans if row[0][1] > 0), key=lambda r: -r[0][1])
        for _, t, name in peaks[:16]:
            focus.setdefault(t, set()).add(name)
            if not actors:
                chosen.add((t, name))
        for t, name in chosen:
            focus.setdefault(t, set()).add(name)
        jobs.update(chosen)
    return [{"frame_id": t, "id": name} for t, name in sorted(jobs)]


def _gait_pages(pack, views, cache, base, frames, motion, report, gait_tiles=None):
    """Keep all five images on one row and reuse the actual original-camera capture."""
    brief = pack["brief"]
    ids = set(pack["frame_ids"])
    depicted = {(p["frame_id"], p["id"]) for p in brief.get("pose_sequence", ())}
    shown = set(depicted)
    shown.update((row["frame_id"], row["id"]) for row in brief.get("poses", ()))
    for f in brief.get("sampled_frames", ()):
        if f in frames:
            shown.update((f, _source_id(p)) for p in frames[f]["players"] if _source_id(p))

    def _clip_alert(a):
        fid, name = a["frame_id"], a["id"]
        lo = hi = fid
        while lo - 1 >= a["start"] and (lo - 1) in ids and (lo - 1, name) in shown:
            lo -= 1
        while hi + 1 <= a["end"] and (hi + 1) in ids and (hi + 1, name) in shown:
            hi += 1
        return a if (lo == a["start"] and hi == a["end"]) else {**a, "start": lo, "end": hi}

    alerts = [
        _clip_alert(a)
        for a in report.get("alerts", ())
        if a["frame_id"] in ids and (a["frame_id"], a["id"]) in depicted
    ]
    if alerts:
        brief["gait_alerts"] = sorted(alerts, key=lambda a: -a["severity"])[:16]
    rows = sorted((name, t) for t, name in depicted if (t, name) in views)
    if not rows:
        return
    brief["gait_views"] = []
    brief["guide"] = dict(brief["guide"])
    brief["guide"]["gait_views"] = (
        "Compare source, projected bones, original camera, side and rear WebGL, in that order. "
        "Read row-major. Screen for crossed shins, heel recovery, foot roll and arm drive. "
        "Only the source is observed. Alerts are hypotheses. Follow gait checks in pose_checks."
    )
    directory = pack["images"][0].parent
    sizes = {}
    for i in range(0, len(rows), 20):
        path = directory / f"gait_sequence_{i // 20 + 1:02d}.jpg"
        tiles = []
        for name, t in rows[i : i + 20]:
            if gait_tiles is None:
                p = next(p for p in motion[t] if _source_id(p) == name)
                frame = frames[t]
                source = cv2.imread(str(base / "raw_jsons" / Path(frame["image"]).name))
                original = cv2.imread(str(cache / f"{t}.jpg"))
                tile, _ = _sequence_tile(source, original, frame, p, p.get("team", ""), {}, sizes)
                cells = [tile[:, :501]]
            else:
                cells = [gait_tiles[t, name]]
            for angle in ("side", "rear"):
                view = cv2.imread(str(views[t, name][angle]))
                if view is None or view.shape[:2] != (164, 164):
                    raise ValueError(f"Missing {angle} view of {name} at {t}")
                cell = _pad(188, 167)
                cell[24:, :164] = view
                _text(cell, angle.upper(), color=_LIME)
                cells.append(cell)
            tiles.append(np.hstack(cells))
            brief["gait_views"].append({"id": name, "frame_id": t, "page": path.name})
        _grid(path, "GAIT    SOURCE   /   JOINTS   /   ORIGINAL CAMERA   /   SIDE   /   REAR", tiles, 2)
        pack["images"].append(path)


def make_review_pack(
    base: Path,
    replay: Path,
    output: Path,
    *,
    frames_per_window: int = 60,
    frame_ids: Sequence[int] | None = None,
    actor_ids: Sequence[str] | None = None,
    dense: bool = False,
    gait: dict | None = None,
    focus: Mapping[int, Sequence[str]] | None = None,
    on_window: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Review the initial or revised replay against the *initial* source JPEGs.

    Explicit source frame IDs render every requested frame, up to 12 per sheet.
    Supplying actor_ids focuses pose sheets on those initial track IDs.
    Dense mode adds full-body, joint and head comparisons for every frame with
    a visible track. focus lists mandatory initial IDs for individual frames.
    Pass a gait report to add side and rear views and populate its coverage.
    If provided, on_window runs on a worker thread after its entire window
    is written. Callbacks can overlap. Return order always follows source time.
    """
    base, replay, output = map(Path, (base, replay, output))
    web = _web(replay)
    raw = _read(_web(base) / "data.json")
    current = raw if _web(base).resolve() == web.resolve() else _read(web / "data.json")
    frames = {f["frameId"]: f for f in current["frames"]}
    motion = {f["frameId"]: f["players"] for f in _read(web / "motion.json")["frames"]}
    fps = raw["meta"]["fps"]
    if (
        fps != current["meta"]["fps"]
        or list(frames) != sorted(motion)
        or list(frames) != [f["frameId"] for f in raw["frames"]]
        or len(frames) != len(current["frames"])
    ):
        raise ValueError("Expected identical, ordered source and replay frame IDs and fps")
    initial = {f["frameId"]: f for f in raw["frames"]}
    kits = {p["id"]: p["kit"] for p in _read(web / "players_appearance.json")["actors"]}
    plan_file = base / "vlm_plan.json"
    plan = _read(plan_file) if plan_file.is_file() else {}
    kicks = [k["frame_id"] for k in plan.get("kick_frames", []) if k["frame_id"] in initial]
    contacts = [{"frame_id": fid, "xyz": initial[fid].get("xyz")} for fid in kicks]
    windows = _windows(frames, frames_per_window, frame_ids)
    samples = [ids if frame_ids is not None else _sample(ids, frames, kicks, fps) for ids in windows]
    focus = {t: set(names) for t, names in (focus or {}).items()}
    jobs = []
    requested = set()
    if gait is not None:
        if not dense:
            raise ValueError("Multiview gait checks need dense review")
        actors = set(actor_ids or ())
        requested = {
            (t, _source_id(p))
            for window in windows
            for t in window
            for p in initial[t]["players"]
            if _source_id(p) in actors and _gait_observation(p)
        }
        for t, name in requested:
            focus.setdefault(t, set()).add(name)
        jobs = _gait_jobs(windows, frames, motion, focus, gait, fps, actors)
    sequence = None
    directions = {}
    if dense:
        ids = [fid for group in windows for fid in group]
        sequence = _dense_subjects(ids, frames, motion, plan, focus, actor_ids, fps)
        if sequence:
            from .review_diagnostics import head_directions

            directions = head_directions(web, {fid: frames[fid] for fid in sequence})
    turf_edges = _turf_edges(web)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=_fast_tempdir(output), prefix="soccer_review_") as temp:
        cache = Path(temp)
        captures = {fid for group in samples for fid in group}
        captures.update(sequence or {})
        views = {}
        if gait is not None:
            from .review_multiview import _view_paths, render_multiview

            shown = {(fid, _source_id(p)) for fid, plist in (sequence or {}).items() for p in plist}
            jobs = [row for row in jobs if (row["frame_id"], row["id"]) in shown]
            views = {
                (row["frame_id"], row["id"]): _view_paths(cache / "views", row["frame_id"], row["id"])
                for row in jobs
            }
            missing = [list(k) for k in sorted(requested - views.keys())]

        def _build_win(i):
            ids = windows[i]
            in_window = set(ids)
            tiles = {key: None for key in views if key[0] in in_window}
            pack = _pack_window(
                base, output, cache, i + 1, ids, samples[i], frames, motion, kits, fps, contacts,
                plan.get("bounce_frames", []), actor_ids, turf_edges, sequence, directions, focus,
                gait_tiles=tiles,
            )
            if gait is not None:
                _gait_pages(pack, views, cache, base, frames, motion, gait, gait_tiles=tiles)
                gaps = [k for k in missing if k[0] in in_window]
                if gaps:
                    pack["brief"]["unshown_gait"] = gaps
                path = pack["images"][0].parent / "brief.json"
                path.write_text(
                    json.dumps(pack["brief"], ensure_ascii=False, allow_nan=False), encoding="utf-8"
                )
            if on_window is not None:
                on_window(pack)
            return pack

        # A private scratch directory and atomic JPEG publication let us start
        # a window while other frames are being drawn. Do not publish a round
        # until both browser batches and all page validators have succeeded.
        stream = len(windows) > 1 and len(captures) >= 64
        with ThreadPoolExecutor(max_workers=2) as rendering, ThreadPoolExecutor(
            max_workers=min(8, len(windows))
        ) as pages:
            original = rendering.submit(capture_frames, replay, cache, sorted(captures))
            pending = {original}
            if gait is not None:
                options = {"_stream": True} if stream and jobs else {}
                alternate = rendering.submit(render_multiview, replay, cache / "views", jobs, **options)
                pending.add(alternate)

            running = {}
            if stream:
                by_frame = {fid: [cache / f"{fid}.jpg"] for fid in captures}
                for (fid, _), paths in views.items():
                    by_frame[fid].extend(paths.values())
                waiting = {
                    i: [p for fid in ids for p in by_frame.get(fid, ())]
                    for i, ids in enumerate(windows)
                }
                while waiting and pending:
                    done, pending = wait(pending, timeout=0.15, return_when=FIRST_COMPLETED)
                    for task in done:
                        task.result()
                    for i, files in list(waiting.items()):
                        while files and files[-1].is_file():
                            files.pop()
                        if not files:
                            running[i] = pages.submit(_build_win, i)
                            del waiting[i]
            original.result()
            if gait is not None:
                actual = {(row["frame_id"], row["id"]): row for row in alternate.result()}
                if actual.keys() != views.keys():
                    raise ValueError("Missing a requested multiview comparison")
                if not stream:
                    views = actual
            for i in range(len(windows)):
                if i not in running:
                    running[i] = pages.submit(_build_win, i)
            packs = [running[i].result() for i in range(len(windows))]

        if gait is not None:
            alerts = gait.get("alerts", ())
            gait["coverage"] = {
                "requested_actors": sorted(actors),
                "requested_samples": len(requested),
                "missing_requested_views": missing,
                "five_view_samples": len(views),
                "alerts_in_briefs": sum(len(p["brief"].get("gait_alerts", ())) for p in packs),
                "total_alerts": len(alerts),
                "peaks_with_five_views": sum((a["frame_id"], a["id"]) in views for a in alerts),
            }
        return packs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames-per-window", type=int, default=60)
    parser.add_argument("--frame-ids", type=int, nargs="+")
    parser.add_argument("--actor-ids", nargs="+")
    parser.add_argument("--dense", action="store_true", help="Add continuous body and head comparisons")
    parser.add_argument(
        "--gait", action="store_true", help="Include gait audit and actual side and rear views"
    )
    options = vars(parser.parse_args())
    if options["gait"]:
        from .review_gait import gait_report

        options["dense"] = True
        options["gait"] = gait_report(_web(options["replay"]), mesh=True)
    else:
        options["gait"] = None
    packs = make_review_pack(**options)
    if options["gait"] is not None:
        path = options["output"] / "gait_audit.json"
        path.write_text(
            json.dumps(options["gait"], ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
        )
    for p in packs:
        print(p["window_id"], p["frame_ids"][0], p["frame_ids"][-1], p["images"][0].parent)


if __name__ == "__main__":
    main()
