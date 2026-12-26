#!/usr/bin/env python3
"""Empirically verify horizontal flip and frame-index offset (delta) for all 6 ISSIA-Soccer
cameras by matching SoccerMaster person detections against ViPER XGTF Person annotations.

Writes ``outputs/player_detection_eval/issia_alignment.json`` for consumption by
``run_pseudo_labels.py --mode public-issia`` / ``--mode public``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.sources import (
    DEFAULT_ISSIA_ALIGN_JSON,
    DEFAULT_ISSIA_ROOT,
    clamp_boxes,
    get_issia_camera_paths,
    parse_issia_xgtf_persons,
    preprocess_soccermaster_image,
)
from soccer_recon.perception.pseudo_label_pipeline.common import (
    box_iou_matrix,
    build_soccermaster_spatial_model,
    infer_soccermaster_spatial_batch,
)


def find_best_delta_for_flip(
    frame_ids: Sequence[int],
    preds: Sequence[Dict[str, np.ndarray]],
    xgtf_boxes: Dict[int, List[List[float]]],
    width: int,
    height: int,
    score_th: float = 0.50,
    iou_th: float = 0.50,
    delta_min: int = -40,
    delta_max: int = 20,
) -> Tuple[float, int, float, float]:
    """Sweep ``delta`` in ``[delta_min, delta_max]`` where ``xgtf_frame = video_frame - delta``
    and return ``(best_f1, best_delta, precision, recall)``.
    """
    best = (-1.0, 0, 0.0, 0.0)
    for delta in range(delta_min, delta_max + 1):
        tp = fp = gt_tot = 0
        for fi, p in zip(frame_ids, preds):
            xgtf_fr = int(fi) - delta
            gt_b = np.asarray(clamp_boxes(xgtf_boxes.get(xgtf_fr, []), width, height), dtype=np.float32).reshape(-1, 4)
            scores = np.asarray(p["det_scores"], dtype=np.float32)
            boxes = np.asarray(p["det_boxes"], dtype=np.float32).reshape(-1, 4)
            mask = scores > score_th
            pb = boxes[mask]
            ps = scores[mask]
            order = np.argsort(-ps)
            pb = pb[order]
            gt_tot += len(gt_b)
            if len(pb) == 0:
                continue
            if len(gt_b) == 0:
                fp += len(pb)
                continue
            ious = box_iou_matrix(pb, gt_b)
            matched = np.zeros(len(gt_b), dtype=bool)
            for r in range(len(pb)):
                bj = int(np.argmax(ious[r]))
                if ious[r, bj] >= iou_th and not matched[bj]:
                    matched[bj] = True
                    tp += 1
                else:
                    fp += 1
        prec = tp / max(tp + fp, 1)
        rec = tp / max(gt_tot, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        if f1 > best[0]:
            best = (f1, delta, prec, rec)
    return best


def verify_issia_alignment(
    issia_root: Path,
    out_json: Path,
    *,
    soccermaster_repo: Path | None = None,
    soccermaster_ckpt_dir: Path | None = None,
    siglip_dir: Path | None = None,
    device: str = "cuda:0",
    batch_size: int = 32,
) -> Dict[str, Dict]:
    """Empirically determine ``(flip, delta)`` for ISSIA cameras 1..6 and write JSON atomically."""
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    model = build_soccermaster_spatial_model(
        device=device,
        checkpoint_dir=soccermaster_ckpt_dir,
        siglip_dir=siglip_dir,
        soccermaster_repo=soccermaster_repo,
        heads=("SoccerNetGSR_Detection",),
    )

    alignment_report: Dict[str, Dict] = {}
    for cam_id in range(1, 7):
        video_path, xgtf_path = get_issia_camera_paths(issia_root, cam_id)
        num_hdr, xgtf_boxes = parse_issia_xgtf_persons(xgtf_path)

        # Decode every 40th frame from frame 400..2900 (~63 frames per cam)
        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sampled_frames: Dict[int, np.ndarray] = {}
        vidx = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if 400 <= vidx <= 2900 and (vidx - 400) % 40 == 0:
                sampled_frames[vidx] = frame_bgr
            vidx += 1
        cap.release()

        best = None
        candidates = {}
        f_idxs = sorted(sampled_frames.keys())
        for flip in (False, True):
            preds: List[Dict] = []
            for start in range(0, len(f_idxs), batch_size):
                chunk = f_idxs[start : start + batch_size]
                tensors = []
                for fi in chunk:
                    fb = cv2.flip(sampled_frames[fi], 1) if flip else sampled_frames[fi]
                    tensors.append(preprocess_soccermaster_image(cv2.cvtColor(fb, cv2.COLOR_BGR2RGB), 512))
                batch_preds = infer_soccermaster_spatial_batch(
                    model,
                    torch.stack(tensors),
                    torch.tensor([[h, w]] * len(chunk), dtype=torch.int64),
                    device=device,
                    use_bf16=False,
                    det_score_th=0.0,
                )
                preds.extend(batch_preds)

            f1, delta, prec, rec = find_best_delta_for_flip(f_idxs, preds, xgtf_boxes, w, h)
            candidates[f"flip={flip}"] = {
                "best_f1": round(f1, 4),
                "best_delta": delta,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
            }
            if best is None or f1 > best["f1"]:
                best = {
                    "flip": flip,
                    "delta": delta,
                    "f1": round(f1, 4),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                }

        alignment_report[str(cam_id)] = {
            "decoded_frames": vidx,
            "resolution": [w, h],
            "xgtf_numframes": num_hdr,
            "best": best,
            "candidates": candidates,
        }
        print(f"[ISSIA ALIGN cam{cam_id}] best={best} | candidates={candidates}", flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(out_json.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(alignment_report, indent=2), encoding="utf-8")
    os.replace(tmp, out_json)
    print(f"Saved ISSIA alignment report -> {out_json}", flush=True)
    return alignment_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issia-root", type=Path, default=DEFAULT_ISSIA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_ISSIA_ALIGN_JSON)
    parser.add_argument("--soccermaster-repo", type=Path, default=None)
    parser.add_argument("--soccermaster-ckpt-dir", type=Path, default=None)
    parser.add_argument("--siglip-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    verify_issia_alignment(
        args.issia_root,
        args.output,
        soccermaster_repo=args.soccermaster_repo,
        soccermaster_ckpt_dir=args.soccermaster_ckpt_dir,
        siglip_dir=args.siglip_dir,
        device=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
