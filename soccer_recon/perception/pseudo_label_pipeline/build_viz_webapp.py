#!/usr/bin/env python3
"""Randomly sample frames from available pseudo-labeled datasets (issia_soccer,
soccernet_v3, worldpose, and optional self) and generate inspection assets
(raw JPEGs, annotated preview thumbnails, and samples.js / samples.json) under
``outputs/pseudo_labels_viz/``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.sources import (
    DEFAULT_ISSIA_ROOT,
    DEFAULT_PSEUDO_ROOT,
    DEFAULT_SELF_SEG_ROOT,
    DEFAULT_SOCCERNET_V3_ROOT,
    DEFAULT_WORLDPOSE_ROOT,
    DEFAULT_WP_GT_ALL_JSON,
    clamp_boxes,
    get_issia_camera_paths,
    load_soccernet_v3_split,
    parse_issia_xgtf_persons,
)
from soccer_recon.perception.pseudo_label_pipeline.common import PITCH_LINES_23

DEFAULT_VIZ_ROOT = WORKSPACE_DIR / "outputs/pseudo_labels_viz"

ROLE_BGR = {
    "player": (92, 214, 92),
    "goalkeeper": (255, 165, 55),
    "referee": (0, 230, 255),
    "other": (175, 175, 175),
    "ball": (220, 60, 255),
    None: (130, 200, 130),
}


def _resolve_image_path(image_path: str) -> Path:
    p = Path(image_path)
    return p if p.is_absolute() else (WORKSPACE_DIR / p)


def _check_jn_consistent(attr: Optional[Dict]) -> Optional[bool]:
    if not attr:
        return None
    jn = attr.get("jersey_number")
    dh = attr.get("digit_head")
    dt = attr.get("digit_tail")
    if jn is None:
        return None
    if dt is None:
        return False
    composed = (dh if dh is not None else 0) * 10 + dt
    return composed == jn


def _build_persons_list(
    base_boxes: List[List[float]],
    base_source: str,
    referees_added: List[Dict],
    person_attributes: List[Dict],
) -> List[Dict]:
    attr_by_idx = {int(a["box_idx"]): a for a in person_attributes}
    persons = []
    for i, b in enumerate(base_boxes):
        a = attr_by_idx.get(i)
        attr_clean = None
        if a is not None:
            attr_clean = {
                "role": a.get("role"),
                "role_prob": a.get("role_prob"),
                "jersey_number": a.get("jersey_number"),
                "jersey_prob": a.get("jersey_prob"),
                "digit_head": a.get("digit_head"),
                "digit_tail": a.get("digit_tail"),
                "match_iou": a.get("match_iou"),
                "sm_score": a.get("sm_score"),
                "jn_consistent": _check_jn_consistent(a),
            }
        persons.append({
            "idx": i,
            "box": [round(float(v), 1) for v in b],
            "source": base_source,
            "attr": attr_clean,
        })
    offset = len(base_boxes)
    for j, r in enumerate(referees_added):
        idx = offset + j
        a = attr_by_idx.get(idx)
        attr_clean = None
        if a is not None:
            attr_clean = {
                "role": a.get("role"),
                "role_prob": a.get("role_prob"),
                "jersey_number": a.get("jersey_number"),
                "jersey_prob": a.get("jersey_prob"),
                "digit_head": a.get("digit_head"),
                "digit_tail": a.get("digit_tail"),
                "match_iou": a.get("match_iou"),
                "sm_score": a.get("sm_score"),
                "jn_consistent": _check_jn_consistent(a),
            }
        persons.append({
            "idx": idx,
            "box": [round(float(v), 1) for v in r["bbox_xyxy"]],
            "source": "yolo11x_referee",
            "ref_meta": {
                "yolo_score": r.get("yolo_score"),
                "sm_score": r.get("sm_score"),
                "sm_role": r.get("sm_role"),
                "sm_role_prob": r.get("sm_role_prob"),
                "match_iou": r.get("match_iou"),
                "pitch_xy_m": r.get("pitch_xy_m"),
                "gate_source": r.get("gate_source"),
            },
            "attr": attr_clean,
        })
    return persons


def _compute_stats(persons: List[Dict], ball: Optional[Dict], kps: List, lines: List) -> Dict:
    n_ref_added = sum(1 for p in persons if p["source"] == "yolo11x_referee")
    n_attr = sum(1 for p in persons if p.get("attr") is not None)
    n_valid_jn = sum(1 for p in persons if p.get("attr") and p["attr"].get("jersey_number") is not None)
    n_jn_cons = sum(1 for p in persons if p.get("attr") and p["attr"].get("jn_consistent") is True)
    dets = (ball or {}).get("detections") or []
    best_ball = float(dets[0]["score"]) if dets else 0.0
    n_ball_ge25 = sum(1 for d in dets if float(d["score"]) >= 0.25)
    n_kp_ge25 = sum(1 for kp in kps if float(kp[3]) >= 0.25)
    n_ln_ge25 = sum(1 for ln in lines if min(float(ln[3]), float(ln[6])) >= 0.25)
    return {
        "n_persons": len(persons),
        "n_ref_added": n_ref_added,
        "n_attr": n_attr,
        "n_valid_jn": n_valid_jn,
        "n_jn_consistent": n_jn_cons,
        "best_ball_score": round(best_ball, 4),
        "n_ball_ge25": n_ball_ge25,
        "n_kp": len(kps),
        "n_kp_ge25": n_kp_ge25,
        "n_lines": len(lines),
        "n_lines_ge25": n_ln_ge25,
    }


def _render_thumbnail(
    bgr: np.ndarray,
    persons: List[Dict],
    ball: Optional[Dict],
    kps: List,
    lines: List,
    out_path: Path,
    thumb_w: int = 520,
) -> None:
    h, w = bgr.shape[:2]
    scale = thumb_w / float(max(w, 1))
    tw = thumb_w
    th = max(1, int(round(h * scale)))
    vis = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)

    for ln in lines:
        _, x1, y1, s1, x2, y2, s2 = ln
        if min(s1, s2) < 0.25:
            continue
        p1 = (int(round(x1 * scale)), int(round(y1 * scale)))
        p2 = (int(round(x2 * scale)), int(round(y2 * scale)))
        cv2.line(vis, p1, p2, (230, 195, 45), 1, cv2.LINE_AA)

    for kp in kps:
        _, kx, ky, sc = kp
        if sc < 0.25:
            continue
        cv2.circle(vis, (int(round(kx * scale)), int(round(ky * scale))), 2, (255, 130, 30), -1, cv2.LINE_AA)

    for p in persons:
        x1, y1, x2, y2 = [int(round(v * scale)) for v in p["box"]]
        if p["source"] == "yolo11x_referee":
            color = (0, 235, 255)
            thick = 2
        else:
            role = (p.get("attr") or {}).get("role")
            color = ROLE_BGR.get(role, (92, 214, 92))
            thick = 1
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        jn = (p.get("attr") or {}).get("jersey_number")
        if p["source"] == "yolo11x_referee":
            cv2.putText(vis, "REF", (x1, max(10, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 235, 255), 1, cv2.LINE_AA)
        elif jn is not None:
            cv2.putText(vis, f"#{jn}", (x1, max(10, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)

    if ball and ball.get("detections"):
        best = ball["detections"][0]
        if float(best["score"]) >= 0.25:
            bx1, by1, bx2, by2 = [v * scale for v in best["bbox_xyxy"]]
            cx, cy = int(round(0.5 * (bx1 + bx2))), int(round(0.5 * (by1 + by2)))
            rad = max(8, int(round(0.75 * max(bx2 - bx1, by2 - by1))))
            ball_color = (230, 50, 255) if ball.get("is_pseudo", True) else (80, 180, 255)
            cv2.circle(vis, (cx, cy), rad, ball_color, 2, cv2.LINE_AA)
            cv2.rectangle(
                vis,
                (int(round(bx1)), int(round(by1))),
                (int(round(bx2)), int(round(by2))),
                ball_color,
                1,
                cv2.LINE_AA,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 84])


def sample_soccernet_v3(
    rng: random.Random,
    n_total: int,
    img_root: Path,
    thumb_root: Path,
    pseudo_root: Path,
    soccernet_root: Path,
) -> List[Dict]:
    print("[soccernet_v3] Sampling...", flush=True)
    split_quotas = [("train", n_total // 2), ("valid", n_total // 4), ("test", n_total - n_total // 2 - n_total // 4)]
    out_samples = []
    seq_no = 0
    for split, quota in split_quotas:
        pl_path = pseudo_root / "soccernet_v3" / f"{split}.jsonl.gz"
        if not pl_path.is_file():
            continue
        gt_list = load_soccernet_v3_split(soccernet_root, split=split)
        gt_by_id = {s["sample_id"]: s for s in gt_list}

        recs = []
        with gzip.open(pl_path, "rt", encoding="utf-8") as f:
            for line in f:
                recs.append(json.loads(line))
        chosen = rng.sample(recs, min(quota, len(recs)))
        chosen.sort(key=lambda r: r["sample_id"])

        for rec in chosen:
            sid = f"snv3_{seq_no:03d}"
            seq_no += 1
            gt_s = gt_by_id[rec["sample_id"]]
            gt_boxes = gt_s["gt_boxes"]
            assert len(gt_boxes) == rec["num_gt_persons"], f"Box count mismatch on {rec['sample_id']}"

            src_img = _resolve_image_path(rec["image_path"])
            dst_img = img_root / "soccernet_v3" / f"{sid}.jpg"
            dst_thumb = thumb_root / "soccernet_v3" / f"{sid}.jpg"
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_img)

            bgr = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            persons = _build_persons_list(gt_boxes, "gt", [], rec["sm_spatial"]["person_attributes"])
            bp = dict(rec["ball_pseudo"])
            bp["is_pseudo"] = True
            kps = rec["sm_spatial"]["keypoints"]
            lines = rec["sm_spatial"]["lines"]
            _render_thumbnail(bgr, persons, bp, kps, lines, dst_thumb)

            out_samples.append({
                "id": sid,
                "dataset": "soccernet_v3",
                "split": split,
                "title": f"{rec['game']} / {rec['sample_id']}",
                "orig_path": rec["image_path"],
                "image_rel": f"images/soccernet_v3/{sid}.jpg",
                "thumb_rel": f"thumbs/soccernet_v3/{sid}.jpg",
                "width": w,
                "height": h,
                "persons": persons,
                "ball": bp,
                "keypoints": kps,
                "lines": lines,
                "stats": _compute_stats(persons, bp, kps, lines),
            })
    print(f"  -> soccernet_v3 done: {len(out_samples)} samples", flush=True)
    return out_samples


def sample_worldpose(
    rng: random.Random,
    n_total: int,
    img_root: Path,
    thumb_root: Path,
    pseudo_root: Path,
    wp_gt_all_json: Path,
) -> List[Dict]:
    print("[worldpose] Sampling...", flush=True)
    gt_all = json.loads(wp_gt_all_json.read_text(encoding="utf-8"))
    split_quotas = [
        ("training", n_total // 2),
        ("validation", n_total // 4),
        ("test", n_total - n_total // 2 - n_total // 4),
    ]
    out_samples = []
    seq_no = 0
    for split, quota in split_quotas:
        if split not in gt_all:
            continue
        pool = []
        for clip, frames_gt in gt_all[split].items():
            if not (pseudo_root / "worldpose" / split / f"{clip}.jsonl.gz").is_file():
                continue
            for fi in range(len(frames_gt)):
                pool.append((clip, fi))
        if not pool:
            continue
        chosen_pairs = rng.sample(pool, min(quota, len(pool)))
        by_clip: Dict[str, List[int]] = defaultdict(list)
        for clip, fi in chosen_pairs:
            by_clip[clip].append(fi)

        for clip in sorted(by_clip.keys()):
            wanted = set(by_clip[clip])
            pl_path = pseudo_root / "worldpose" / split / f"{clip}.jsonl.gz"
            found = {}
            with gzip.open(pl_path, "rt", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx in wanted:
                        rec = json.loads(line)
                        found[int(rec["frame_index"])] = rec
                        if len(found) == len(wanted):
                            break
            for fi in sorted(wanted):
                rec = found[fi]
                sid = f"wp_{seq_no:03d}"
                seq_no += 1
                gt_boxes = gt_all[split][clip][fi]
                assert len(gt_boxes) == rec["num_gt_persons"], f"Box mismatch on worldpose {clip}:{fi}"

                src_img = _resolve_image_path(rec["image_path"])
                dst_img = img_root / "worldpose" / f"{sid}.jpg"
                dst_thumb = thumb_root / "worldpose" / f"{sid}.jpg"
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_img, dst_img)

                bgr = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
                h, w = bgr.shape[:2]
                persons = _build_persons_list(gt_boxes, "gt", [], rec["sm_spatial"]["person_attributes"])
                bp = dict(rec["ball_pseudo"])
                bp["is_pseudo"] = True
                kps = rec["sm_spatial"]["keypoints"]
                lines = rec["sm_spatial"]["lines"]
                _render_thumbnail(bgr, persons, bp, kps, lines, dst_thumb)

                out_samples.append({
                    "id": sid,
                    "dataset": "worldpose",
                    "split": split,
                    "title": f"{clip} · frame {fi:06d}",
                    "orig_path": rec["image_path"],
                    "image_rel": f"images/worldpose/{sid}.jpg",
                    "thumb_rel": f"thumbs/worldpose/{sid}.jpg",
                    "width": w,
                    "height": h,
                    "persons": persons,
                    "ball": bp,
                    "keypoints": kps,
                    "lines": lines,
                    "stats": _compute_stats(persons, bp, kps, lines),
                })
    print(f"  -> worldpose done: {len(out_samples)} samples", flush=True)
    return out_samples


def sample_issia(
    rng: random.Random,
    n_total: int,
    img_root: Path,
    thumb_root: Path,
    pseudo_root: Path,
    issia_root: Path,
) -> List[Dict]:
    print("[issia_soccer] Sampling...", flush=True)
    base_q = n_total // 6
    rem = n_total % 6
    cam_quotas = [(cid, base_q + (1 if cid <= rem else 0)) for cid in range(1, 7)]

    out_samples = []
    seq_no = 0
    for cid, quota in cam_quotas:
        pl_path = pseudo_root / "issia_soccer" / f"cam{cid}.jsonl.gz"
        if not pl_path.is_file():
            continue
        recs = []
        with gzip.open(pl_path, "rt", encoding="utf-8") as f:
            for line in f:
                recs.append(json.loads(line))
        if not recs:
            continue
        chosen = rng.sample(recs, min(quota, len(recs)))
        chosen_by_vidx = {int(r["video_frame"]): r for r in chosen}
        max_wanted = max(chosen_by_vidx.keys())

        video_path, xgtf_path = get_issia_camera_paths(issia_root, cid)
        _, xgtf_boxes = parse_issia_xgtf_persons(xgtf_path)

        cap = cv2.VideoCapture(str(video_path))
        frames_bgr = {}
        vidx = 0
        while vidx <= max_wanted:
            ret, frame = cap.read()
            if not ret:
                break
            if vidx in chosen_by_vidx:
                rec = chosen_by_vidx[vidx]
                if rec.get("alignment", {}).get("flip", False):
                    frame = cv2.flip(frame, 1)
                frames_bgr[vidx] = frame
            vidx += 1
        cap.release()

        for vidx in sorted(chosen_by_vidx.keys()):
            rec = chosen_by_vidx[vidx]
            bgr = frames_bgr[vidx]
            h, w = bgr.shape[:2]
            sid = f"issia_{seq_no:03d}"
            seq_no += 1

            xf = int(rec["xgtf_frame"])
            gt_boxes = clamp_boxes(xgtf_boxes.get(xf, []), w, h)
            assert len(gt_boxes) == rec["num_gt_persons"], f"Box mismatch on ISSIA cam{cid} v{vidx}"

            dst_img = img_root / "issia_soccer" / f"{sid}.jpg"
            dst_thumb = thumb_root / "issia_soccer" / f"{sid}.jpg"
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst_img), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            persons = _build_persons_list(gt_boxes, "gt", [], rec["sm_spatial"]["person_attributes"])
            bp = dict(rec["ball_pseudo"])
            bp["is_pseudo"] = True
            kps = rec["sm_spatial"]["keypoints"]
            lines = rec["sm_spatial"]["lines"]
            _render_thumbnail(bgr, persons, bp, kps, lines, dst_thumb)

            out_samples.append({
                "id": sid,
                "dataset": "issia_soccer",
                "split": f"cam{cid}",
                "title": f"cam{cid} · vidx {vidx} (xgtf {xf})",
                "orig_path": f"{rec['video_path']}#frame={vidx}",
                "image_rel": f"images/issia_soccer/{sid}.jpg",
                "thumb_rel": f"thumbs/issia_soccer/{sid}.jpg",
                "width": w,
                "height": h,
                "persons": persons,
                "ball": bp,
                "keypoints": kps,
                "lines": lines,
                "stats": _compute_stats(persons, bp, kps, lines),
            })
    print(f"  -> issia_soccer done: {len(out_samples)} samples", flush=True)
    return out_samples


def sample_self(
    rng: random.Random,
    n_total: int,
    img_root: Path,
    thumb_root: Path,
    pseudo_root: Path,
    self_seg_root: Path,
) -> List[Dict]:
    print("[self] Sampling...", flush=True)
    summary = json.loads((self_seg_root / "summary.json").read_text(encoding="utf-8"))
    seqs_by_split: Dict[str, List[Dict]] = defaultdict(list)
    for s in summary["sequences"]:
        seqs_by_split[s["split"]].append(s)

    split_quotas = [
        ("train", "train", n_total // 2),
        ("val", "validation", n_total // 4),
        ("test", "test", n_total - n_total // 2 - n_total // 4),
    ]
    out_samples = []
    seq_no = 0
    for split, sp_dir, quota in split_quotas:
        seqs = seqs_by_split[split]
        if not seqs:
            continue
        weights = [int(s["counts"]["frames"]) for s in seqs]
        cum = np.cumsum(weights)
        total_fr = int(cum[-1])
        picked_global = sorted(rng.sample(range(total_fr), min(quota, total_fr)))

        by_seq: Dict[int, List[int]] = defaultdict(list)
        for g in picked_global:
            si = int(np.searchsorted(cum, g, side="right"))
            prev = int(cum[si - 1]) if si > 0 else 0
            by_seq[si].append(g - prev)

        for si in sorted(by_seq.keys()):
            seq = seqs[si]
            wanted_line_idxs = set(by_seq[si])
            pl_path = pseudo_root / "self" / sp_dir / f"{seq['sequence_id']}.jsonl.gz"
            if not pl_path.is_file():
                continue
            found = {}
            with gzip.open(pl_path, "rt", encoding="utf-8") as f:
                for li, line in enumerate(f):
                    if li in wanted_line_idxs:
                        found[li] = json.loads(line)
                        if len(found) == len(wanted_line_idxs):
                            break

            for li in sorted(wanted_line_idxs):
                rec = found[li]
                sid = f"self_{seq_no:03d}"
                seq_no += 1

                src_img = _resolve_image_path(rec["image_path"])
                src_json = src_img.with_suffix(".json")
                jd = json.loads(src_json.read_text(encoding="utf-8"))

                ex_players = [
                    o["bbox_xyxy_px"] for o in jd["annotations_2d"]["objects"] if o["class_id"] == 1
                ]
                orig_balls = [
                    {
                        "bbox_xyxy": [round(float(v), 2) for v in o["bbox_xyxy_px"]],
                        "score": round(float(o.get("confidence", 1.0)), 4),
                    }
                    for o in jd["annotations_2d"]["objects"]
                    if o["class_id"] == 0
                ]
                orig_balls.sort(key=lambda d: -d["score"])
                ball_obj = {
                    "model": "self_original_yoloh (ref only)",
                    "imgsz": None,
                    "conf_threshold": 0.0,
                    "detections": orig_balls,
                    "best": orig_balls[0] if orig_balls else None,
                    "is_pseudo": False,
                }

                assert len(ex_players) == rec["self_existing_players_count"], (
                    f"Player count mismatch on {rec['sequence_id']}:{rec['frame_id']}"
                )

                dst_img = img_root / "self" / f"{sid}.jpg"
                dst_thumb = thumb_root / "self" / f"{sid}.jpg"
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_img, dst_img)

                bgr = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
                h, w = bgr.shape[:2]
                persons = _build_persons_list(
                    ex_players,
                    "self_player",
                    rec["self_referees_added"],
                    rec["sm_spatial"]["person_attributes"],
                )
                kps = rec["sm_spatial"]["keypoints"]
                lines = rec["sm_spatial"]["lines"]
                _render_thumbnail(bgr, persons, ball_obj, kps, lines, dst_thumb)

                out_samples.append({
                    "id": sid,
                    "dataset": "self",
                    "split": sp_dir,
                    "title": f"{rec['match_key']} · {rec['sequence_id']} · f{rec['frame_id']}",
                    "orig_path": rec["image_path"],
                    "image_rel": f"images/self/{sid}.jpg",
                    "thumb_rel": f"thumbs/self/{sid}.jpg",
                    "width": w,
                    "height": h,
                    "persons": persons,
                    "ball": ball_obj,
                    "keypoints": kps,
                    "lines": lines,
                    "stats": _compute_stats(persons, ball_obj, kps, lines),
                })
    print(f"  -> self done: {len(out_samples)} samples", flush=True)
    return out_samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-dataset", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pseudo-root", type=Path, default=DEFAULT_PSEUDO_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_VIZ_ROOT)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["soccernet_v3", "worldpose", "issia_soccer", "self"],
        default=None,
        help="Datasets to sample (default: all datasets present under --pseudo-root).",
    )
    parser.add_argument("--issia-root", type=Path, default=DEFAULT_ISSIA_ROOT)
    parser.add_argument("--soccernet-root", type=Path, default=DEFAULT_SOCCERNET_V3_ROOT)
    parser.add_argument("--worldpose-root", type=Path, default=DEFAULT_WORLDPOSE_ROOT)
    parser.add_argument("--worldpose-gt-all-json", type=Path, default=DEFAULT_WP_GT_ALL_JSON)
    parser.add_argument("--self-seg-root", type=Path, default=DEFAULT_SELF_SEG_ROOT)
    args = parser.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)

    datasets = args.datasets or [
        ds for ds in ("soccernet_v3", "worldpose", "issia_soccer", "self")
        if (args.pseudo_root / ds).is_dir()
    ]
    if not datasets:
        raise FileNotFoundError(f"No pseudo-label dataset directories found under {args.pseudo_root}")

    img_root = args.out_dir / "images"
    thumb_root = args.out_dir / "thumbs"
    data_root = args.out_dir / "data"
    for d in (img_root, thumb_root, data_root):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    all_samples = []
    if "soccernet_v3" in datasets:
        all_samples.extend(sample_soccernet_v3(rng, args.per_dataset, img_root, thumb_root, args.pseudo_root, args.soccernet_root))
    if "worldpose" in datasets:
        all_samples.extend(sample_worldpose(rng, args.per_dataset, img_root, thumb_root, args.pseudo_root, args.worldpose_gt_all_json))
    if "issia_soccer" in datasets:
        all_samples.extend(sample_issia(rng, args.per_dataset, img_root, thumb_root, args.pseudo_root, args.issia_root))
    if "self" in datasets:
        all_samples.extend(sample_self(rng, args.per_dataset, img_root, thumb_root, args.pseudo_root, args.self_seg_root))

    ds_summary = {}
    for ds in datasets:
        sub = [s for s in all_samples if s["dataset"] == ds]
        ds_summary[ds] = {
            "count": len(sub),
            "splits": sorted({s["split"] for s in sub}),
            "with_ball_ge25": sum(1 for s in sub if s["stats"]["n_ball_ge25"] > 0),
            "with_ref_added": sum(1 for s in sub if s["stats"]["n_ref_added"] > 0),
            "total_ref_added": sum(s["stats"]["n_ref_added"] for s in sub),
            "total_persons": sum(s["stats"]["n_persons"] for s in sub),
            "total_valid_jn": sum(s["stats"]["n_valid_jn"] for s in sub),
            "total_jn_consistent": sum(s["stats"]["n_jn_consistent"] for s in sub),
            "avg_kp_ge25": round(sum(s["stats"]["n_kp_ge25"] for s in sub) / max(len(sub), 1), 2),
            "avg_lines_ge25": round(sum(s["stats"]["n_lines_ge25"] for s in sub) / max(len(sub), 1), 2),
        }

    payload = {
        "meta": {
            "seed": args.seed,
            "per_dataset": args.per_dataset,
            "total": len(all_samples),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pitch_lines_23": PITCH_LINES_23,
            "datasets": ds_summary,
        },
        "samples": all_samples,
    }

    json_str = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    (data_root / "samples.json").write_text(json_str, encoding="utf-8")
    (data_root / "samples.js").write_text(f"window.PSEUDO_VIZ_DATA = {json_str};\n", encoding="utf-8")

    print(
        f"\nDONE in {time.monotonic() - t0:.1f}s -> {args.out_dir} "
        f"(total={len(all_samples)}, samples.json={len(json_str) / 1e6:.2f} MB)",
        flush=True,
    )
    print(json.dumps(ds_summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
