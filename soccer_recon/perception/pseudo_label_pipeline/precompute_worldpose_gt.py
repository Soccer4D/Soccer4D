#!/usr/bin/env python3
"""Precompute WorldPose 2D GT bounding boxes via SMPL-X 3D->2D distorted projection.

Writes ``outputs/player_detection_eval/worldpose_gt_boxes_all.json`` across
``training``, ``validation``, and ``test`` splits for consumption by both
``run_pseudo_labels.py`` and ``soccer_recon.perception.data.prepare_index``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import smplx
import torch

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.sources import DEFAULT_WORLDPOSE_ROOT, DEFAULT_WP_GT_ALL_JSON
from soccer_recon.perception.geometry import DEFAULT_SMPLX_DIR


@torch.no_grad()
def project_clip(
    wp_root: Path,
    clip: str,
    bm,
    device: torch.device,
    batch_size: int = 2048,
    image_wh: tuple[float, float] = (1920.0, 1080.0),
):
    """Project all visible SMPL-X people in a WorldPose clip to distorted 2D xyxy boxes."""
    ann_dir = wp_root / "annotations" / clip
    K_all = np.load(ann_dir / "K.npy", mmap_mode="r")
    k_all = np.load(ann_dir / "k.npy", mmap_mode="r")
    root_all = np.load(ann_dir / "root_pose.npy", mmap_mode="r")
    body_all = np.load(ann_dir / "body_pose.npy", mmap_mode="r")
    transl_all = np.load(ann_dir / "transl.npy", mmap_mode="r")
    betas_all = np.load(ann_dir / "betas.npy", mmap_mode="r")
    vis_all = np.load(ann_dir / "visible.npy", mmap_mode="r")

    _, T = vis_all.shape
    pids, fids = np.nonzero(vis_all)
    n_inst = len(pids)

    roots = torch.from_numpy(np.asarray(root_all[pids, fids], dtype=np.float32))
    bodies = torch.from_numpy(np.asarray(body_all[pids, fids], dtype=np.float32))
    transls = torch.from_numpy(np.asarray(transl_all[pids, fids], dtype=np.float32))
    betas = torch.from_numpy(np.asarray(betas_all[pids, :10], dtype=np.float32))
    Ks = torch.from_numpy(np.asarray(K_all[fids], dtype=np.float32))
    ks = torch.from_numpy(np.asarray(k_all[fids, :2], dtype=np.float32))

    ow, oh = float(image_wh[0]), float(image_wh[1])
    per_frame_boxes = [[] for _ in range(T)]
    total_valid = 0
    total_tiny = 0

    for start in range(0, n_inst, batch_size):
        end = min(start + batch_size, n_inst)
        m = end - start
        z = lambda width: torch.zeros(m, width, device=device)
        out = bm(
            global_orient=roots[start:end].to(device),
            body_pose=bodies[start:end].to(device),
            betas=betas[start:end].to(device),
            transl=transls[start:end].to(device),
            left_hand_pose=z(45),
            right_hand_pose=z(45),
            jaw_pose=z(3),
            leye_pose=z(3),
            reye_pose=z(3),
            expression=z(10),
        )
        verts = out.vertices
        Kf = Ks[start:end].to(device)
        kf = ks[start:end].to(device)

        y = verts / verts[:, :, 2:3]
        proj = torch.einsum("bij,bkj->bki", Kf, y)[:, :, :2]
        c = Kf[:, [0, 1], [2, 2]][:, None]
        f = Kf[:, 0, 0][:, None, None]
        d = (proj - c) / f
        r2 = (d ** 2).sum(-1, keepdim=True)
        k1 = kf[:, 0:1, None]
        k2 = kf[:, 1:2, None]
        proj = c + (proj - c) * (1.0 + k1 * r2 + k2 * (r2 ** 2))

        in_front = verts[:, :, 2].min(dim=1).values > 0
        lo = proj.min(dim=1).values
        hi = proj.max(dim=1).values
        in_img = in_front & (hi[:, 0] > 0) & (hi[:, 1] > 0) & (lo[:, 0] < ow) & (lo[:, 1] < oh)

        x1 = lo[:, 0].clamp(0.0, ow).cpu().numpy()
        y1 = lo[:, 1].clamp(0.0, oh).cpu().numpy()
        x2 = hi[:, 0].clamp(0.0, ow).cpu().numpy()
        y2 = hi[:, 1].clamp(0.0, oh).cpu().numpy()
        valid_np = in_img.cpu().numpy()
        fids_batch = fids[start:end]

        for j in range(m):
            if not valid_np[j]:
                continue
            bw = float(x2[j] - x1[j])
            bh = float(y2[j] - y1[j])
            if bw < 1.0 or bh < 1.0:
                total_tiny += 1
                continue
            per_frame_boxes[int(fids_batch[j])].append([
                round(float(x1[j]), 2),
                round(float(y1[j]), 2),
                round(float(x2[j]), 2),
                round(float(y2[j]), 2),
            ])
            total_valid += 1

    return T, total_valid, total_tiny, per_frame_boxes


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worldpose-root", type=Path, default=DEFAULT_WORLDPOSE_ROOT)
    parser.add_argument("--smplx-dir", type=Path, default=DEFAULT_SMPLX_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_WP_GT_ALL_JSON)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--splits", nargs="+", default=["training", "validation", "test"])
    args = parser.parse_args()

    t0 = time.monotonic()
    dev_str = args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    device = torch.device(dev_str)
    bm = smplx.create(
        str(args.smplx_dir),
        "smplx",
        gender="neutral",
        num_betas=10,
        use_pca=False,
        flat_hand_mean=True,
    ).to(device).eval()
    bm.requires_grad_(False)

    sa = json.loads((args.worldpose_root / "split_assignment.json").read_text(encoding="utf-8"))
    result = {}
    for split in args.splits:
        clips = sa["splits"][split]["clips"]
        split_data = {}
        tot_f = tot_b = tot_tiny = 0
        for clip in clips:
            T, nb, ntiny, boxes = project_clip(
                args.worldpose_root, clip, bm, device, batch_size=args.batch_size
            )
            split_data[clip] = boxes
            tot_f += T
            tot_b += nb
            tot_tiny += ntiny
            print(f"  [{split}] {clip}: frames={T}, valid_boxes={nb}, tiny_skipped={ntiny}", flush=True)
        result[split] = split_data
        print(f"[SUMMARY {split}] clips={len(clips)}, frames={tot_f}, valid_boxes={tot_b}, tiny_skipped={tot_tiny}", flush=True)

    _atomic_write_json(args.output, result)
    print(f"Saved {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
