#!/usr/bin/env python3
"""Unified multi-GPU pseudo-label generator across all 4 soccer datasets:
1. issia_soccer  (cam1..6, vidx >= 397, 15,611 frames): yolo-issia-ball-opt.pt + SoccerMaster Spatial
2. soccernet_v3  (train/valid/test, 33,986 frames):     yolo-sn-ball-opt.pt    + SoccerMaster Spatial
3. worldpose     (train/val/test, 152,392 frames):      yolo-sn-ball-opt.pt    + SoccerMaster Spatial
4. self          (train/val/test, optional local data): YOLO11x@1280 + Scheme-A Referee Gating + SoccerMaster Spatial

All outputs are written atomically (with resume support) under outputs/pseudo_labels/
without modifying any file under data/.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from soccer_recon.perception.data.sources import (
    DEFAULT_ISSIA_ALIGN_JSON,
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
    preprocess_soccermaster_image,
)
from soccer_recon.perception.pseudo_label_pipeline.common import (
    DEFAULT_SM_CKPT_DIR,
    DEFAULT_YOLO11X_PT,
    DEFAULT_YOLO_ISSIA_BALL_PT,
    DEFAULT_YOLO_SN_BALL_PT,
    ID2ROLE,
    KP_WORLD_57_CENTERED,
    PITCH_LINES_23,
    align_sm_attributes_to_boxes,
    build_soccermaster_spatial_model,
    build_yolo_backend,
    gate_self_referees_scheme_a,
    infer_soccermaster_spatial_batch,
    infer_yolo_batch,
    preprocess_bgr_letterbox_u8,
    sha256_file,
    sm_tensor_from_letterboxed_bchw_u8,
)

DEFAULT_OUT_ROOT = DEFAULT_PSEUDO_ROOT


def _rel_path(p: Path | str) -> str:
    try:
        return str(Path(p).resolve().relative_to(WORKSPACE_DIR.resolve()))
    except Exception:
        return str(p)


def _format_ball_pseudo(
    yolo_pred: Dict[str, np.ndarray],
    model_name: str,
    imgsz: int,
    conf_th: float,
    max_keep: int = 5,
) -> Dict:
    boxes = yolo_pred["boxes"]
    scores = yolo_pred["scores"]
    dets = []
    for b, sc in zip(boxes, scores):
        if float(sc) < conf_th:
            continue
        dets.append({
            "bbox_xyxy": [round(float(v), 2) for v in b],
            "score": round(float(sc), 4),
        })
        if len(dets) >= max_keep:
            break
    return {
        "model": model_name,
        "imgsz": imgsz,
        "conf_threshold": conf_th,
        "detections": dets,
        "best": dets[0] if dets else None,
    }


def _atomic_write_jsonl_gz(final_path: Path, records: Sequence[Dict]) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_suffix(final_path.suffix + f".{os.getpid()}.tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=1) as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False))
            f.write("\n")
    os.replace(tmp_path, final_path)


def _lpt_assign(items: List[Tuple[int, object]], num_buckets: int) -> List[List[object]]:
    """Longest-Processing-Time greedy load balancing across GPU ranks."""
    buckets = [[] for _ in range(num_buckets)]
    loads = [0] * num_buckets
    for weight, obj in sorted(items, key=lambda x: -x[0]):
        b = int(np.argmin(loads))
        buckets[b].append(obj)
        loads[b] += weight
    return buckets


def _resolve_world_size(requested_gpus: int, max_gpus: Optional[int] = None) -> int:
    avail = torch.cuda.device_count()
    if avail <= 0:
        raise RuntimeError("CUDA GPU is required for pseudo-label generation (torch.cuda.device_count() == 0).")
    ws = min(requested_gpus, avail)
    if max_gpus is not None:
        ws = min(ws, max_gpus)
    return max(1, ws)


# ---------------------------------------------------------------------------
# MODE: VERIFY (weights, BF16/FP16 equivalence, ball sanity, Scheme-A visual)
# ---------------------------------------------------------------------------
def mode_verify(args) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for --mode verify.")
    device = "cuda:0"
    torch.cuda.set_device(0)

    print("=== 1. Loading & verifying checkpoints (strict=True) ===", flush=True)
    sm_model = build_soccermaster_spatial_model(
        device=device,
        checkpoint_dir=args.soccermaster_ckpt_dir,
        siglip_dir=args.siglip_dir,
        soccermaster_repo=args.soccermaster_repo,
    )
    yolo_sn_fp16, stride_sn = build_yolo_backend(args.yolo_sn_ball_weights, device=device, fp16=True)
    yolo_sn_fp32, _ = build_yolo_backend(args.yolo_sn_ball_weights, device=device, fp16=False)
    yolo_issia_fp16, stride_issia = build_yolo_backend(args.yolo_issia_ball_weights, device=device, fp16=True)
    yolo11x_fp16 = None
    stride_11x = None
    if args.yolo11x_weights.is_file():
        yolo11x_fp16, stride_11x = build_yolo_backend(args.yolo11x_weights, device=device, fp16=True)
    print(
        f"Checkpoints loaded cleanly! strides=(sn={stride_sn}, issia={stride_issia}, yolo11x={stride_11x})",
        flush=True,
    )

    print("\n=== 2. Precision & preprocessing equivalence check ===", flush=True)
    if args.soccernet_root.is_dir():
        sn_samples = load_soccernet_v3_split(args.soccernet_root, split="valid")[:8]
        lb_tensors = []
        cpu_sm_tensors = []
        sizes = []
        for s in sn_samples:
            bgr = cv2.imread(s["image_path"], cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            lb_tensors.append(preprocess_bgr_letterbox_u8(bgr, imgsz=1280, stride=32))
            with Image.open(s["image_path"]) as im:
                cpu_sm_tensors.append(preprocess_soccermaster_image(im.convert("RGB"), 512))
            sizes.append([h, w])
        lb_batch = torch.stack(lb_tensors, dim=0)
        sizes_t = torch.tensor(sizes, dtype=torch.int64)

        b_fp16 = infer_yolo_batch(yolo_sn_fp16, lb_batch, sizes_t, device, conf_thres=0.25, iou_thres=0.70, max_det=5)
        b_fp32 = infer_yolo_batch(yolo_sn_fp32, lb_batch, sizes_t, device, conf_thres=0.25, iou_thres=0.70, max_det=5)
        ball_top1_diffs = [
            float(np.max(np.abs(p16["boxes"][0] - p32["boxes"][0])))
            for p16, p32 in zip(b_fp16, b_fp32)
            if len(p16["boxes"]) and len(p32["boxes"])
        ]
        print(
            f"  Ball YOLO FP16 vs FP32: fp16_detected={sum(len(p['boxes']) > 0 for p in b_fp16)}/{len(sn_samples)}, "
            f"fp32_detected={sum(len(p['boxes']) > 0 for p in b_fp32)}/{len(sn_samples)}, "
            f"max_top1_box_diff={max(ball_top1_diffs) if ball_top1_diffs else 0.0:.3f}px",
            flush=True,
        )

        sm_gpu_in = sm_tensor_from_letterboxed_bchw_u8(lb_batch, sizes_t, device=device, image_size=512)
        sm_cpu_in = torch.stack(cpu_sm_tensors, dim=0).to(device)
        print(
            f"  SM input tensor mean_abs_diff (GPU-letterbox-unpad vs CPU-PIL): {(sm_gpu_in - sm_cpu_in).abs().mean().item():.4f}",
            flush=True,
        )

        sm_fast = infer_soccermaster_spatial_batch(sm_model, sm_gpu_in, sizes_t, device=device, use_bf16=True)
        sm_ref = infer_soccermaster_spatial_batch(sm_model, sm_cpu_in, sizes_t, device=device, use_bf16=False)
        print(f"  SM Keypoints count (BF16 vs FP32): {[len(x['keypoints']) for x in sm_fast]} vs {[len(x['keypoints']) for x in sm_ref]}", flush=True)
        print(f"  SM Lines     count (BF16 vs FP32): {[len(x['lines']) for x in sm_fast]} vs {[len(x['lines']) for x in sm_ref]}", flush=True)
        print(
            f"  SM Det(>.5)  count (BF16 vs FP32): {[int((x['det_scores'] >= 0.5).sum()) for x in sm_fast]} vs {[int((x['det_scores'] >= 0.5).sum()) for x in sm_ref]}",
            flush=True,
        )
    else:
        print(f"  [SKIP] SoccerNet-v3 root not found: {args.soccernet_root}", flush=True)

    vp, _ = get_issia_camera_paths(args.issia_root, 3)
    if vp.is_file():
        cap = cv2.VideoCapture(str(vp))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 1000)
        issia_lbs, issia_sz = [], []
        for _ in range(4):
            ret, fr = cap.read()
            if ret:
                issia_lbs.append(preprocess_bgr_letterbox_u8(fr, imgsz=1280, stride=32))
                issia_sz.append([fr.shape[0], fr.shape[1]])
        cap.release()
        if issia_lbs:
            b_issia = infer_yolo_batch(yolo_issia_fp16, torch.stack(issia_lbs), torch.tensor(issia_sz), device, conf_thres=0.10, max_det=5)
            print(
                f"  ISSIA cam3 ball detector top1 scores on {len(issia_lbs)} frames: "
                f"{[round(float(p['scores'][0]), 3) if len(p['scores']) else None for p in b_issia]}",
                flush=True,
            )
    else:
        print(f"  [SKIP] ISSIA cam3 video not found: {vp}", flush=True)

    print("\n=== 3. Optional visual verification of Scheme-A referee gating on data/self ===", flush=True)
    test_frames = [
        ("m01_train", "train/broadcast_m01_s0001/00000000185"),
        ("m02_val", "validation/broadcast_m02_s0001/00000000148"),
        ("m03_train", "train/broadcast_m03_s0001/00000001083"),
        ("m04_train", "train/broadcast_m04_s0001/00000000147"),
        ("m05_test_cen", "test/broadcast_m05_s0001/00000000224"),
        ("m05_test_ctx", "test/broadcast_m05_s0001/00000000210"),
        ("m06_train", "train/broadcast_m06_s0001/00000000091"),
        ("m07_train", "train/broadcast_m07_s0001/00000000148"),
    ]
    if yolo11x_fp16 is None or not args.self_seg_root.is_dir():
        print(f"  [SKIP] data/self segments or yolo11x.pt not present ({args.self_seg_root})", flush=True)
    else:
        vis_dir = args.output_root / "_verify_scheme_a"
        vis_dir.mkdir(parents=True, exist_ok=True)
        for tag, rel_base in test_frames:
            jp = args.self_seg_root / (rel_base + ".json")
            ip = args.self_seg_root / (rel_base + ".jpg")
            if not (jp.is_file() and ip.is_file()):
                continue
            jd = json.loads(jp.read_text(encoding="utf-8"))
            bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            lb = preprocess_bgr_letterbox_u8(bgr, imgsz=1280, stride=32).unsqueeze(0)
            sz_t = torch.tensor([[h, w]], dtype=torch.int64)

            y_pred = infer_yolo_batch(yolo11x_fp16, lb, sz_t, device, conf_thres=0.15, iou_thres=0.70, classes=[0], max_det=100)[0]
            sm_in = sm_tensor_from_letterboxed_bchw_u8(lb, sz_t, device=device, image_size=512)
            sm_pred = infer_soccermaster_spatial_batch(sm_model, sm_in, sz_t, device=device, use_bf16=True)[0]

            ex_players = np.asarray(
                [o["bbox_xyxy_px"] for o in jd["annotations_2d"]["objects"] if o["class_id"] == 1],
                dtype=np.float32,
            ).reshape(-1, 4)
            cam = jd["camera"] if jd.get("camera_valid") and jd.get("camera") else None

            added = gate_self_referees_scheme_a(
                existing_players_xyxy=ex_players,
                yolo_boxes=y_pred["boxes"],
                yolo_scores=y_pred["scores"],
                sm_pred=sm_pred,
                width=w,
                height=h,
                self_camera=cam,
            )

            vis = bgr.copy()
            for b in y_pred["boxes"]:
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (160, 160, 160), 1)
            for b in ex_players:
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
            for a in added:
                x1, y1, x2, y2 = map(int, a["bbox_xyxy"])
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 3)
                lbl = f"REF y:{a['yolo_score']:.2f} s:{a['sm_score']:.2f} {a['gate_source'][:4]}"
                cv2.putText(vis, lbl, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            for _, kx, ky, ksc in sm_pred["keypoints"]:
                if ksc >= 0.25:
                    cv2.circle(vis, (int(kx), int(ky)), 4, (255, 100, 0), -1)

            out_img = vis_dir / f"{tag}_ex{len(ex_players)}_y{len(y_pred['boxes'])}_ref{len(added)}.jpg"
            cv2.imwrite(str(out_img), vis)
            print(
                f"  [{tag:12s}] cam_valid={bool(cam)}, kps={len(sm_pred['keypoints'])}, lines={len(sm_pred['lines'])}, "
                f"ex_players={len(ex_players)}, yolo_raw={len(y_pred['boxes'])}, schemeA_added={len(added)}",
                flush=True,
            )

    print("VERIFY_PIPELINE_OK", flush=True)


# ---------------------------------------------------------------------------
# PUBLIC DATASET WORKERS (SoccerNet-v3, WorldPose, ISSIA-Soccer)
# ---------------------------------------------------------------------------
class PublicImageDataset(Dataset):
    def __init__(self, samples: List[Dict], imgsz: int = 1280, stride: int = 32):
        self.samples = samples
        self.imgsz = imgsz
        self.stride = stride

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        bgr = cv2.imread(s["image_path"], cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {s['image_path']}")
        h, w = bgr.shape[:2]
        lb_u8 = preprocess_bgr_letterbox_u8(bgr, imgsz=self.imgsz, stride=self.stride)
        return idx, lb_u8, torch.tensor([h, w], dtype=torch.int64)


def _collate_lb(batch):
    idxs = torch.tensor([b[0] for b in batch], dtype=torch.int64)
    sizes = torch.stack([b[2] for b in batch], dim=0)
    tensors = [b[1] for b in batch]
    if len({t.shape for t in tensors}) == 1:
        return idxs, torch.stack(tensors, dim=0), sizes
    max_h = max(t.shape[1] for t in tensors)
    max_w = max(t.shape[2] for t in tensors)
    out = torch.full((len(tensors), 3, max_h, max_w), 114, dtype=torch.uint8)
    for i, t in enumerate(tensors):
        out[i, :, : t.shape[1], : t.shape[2]] = t
    return idxs, out, sizes


def _soccernet_v3_worker(
    rank: int,
    world_size: int,
    split: str,
    samples: List[Dict],
    batch_size: int,
    num_workers: int,
    ball_conf: float,
    tmp_dir: Path,
    yolo_sn_ball_weights: Path,
    sm_repo: Optional[Path],
    sm_ckpt_dir: Optional[Path],
    siglip_dir: Optional[Path],
) -> None:
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)

    indices = list(range(rank, len(samples), world_size))
    sub = [samples[i] for i in indices]

    ball_model, stride = build_yolo_backend(yolo_sn_ball_weights, device=device, fp16=True)
    sm_model = build_soccermaster_spatial_model(
        device=device,
        checkpoint_dir=sm_ckpt_dir,
        siglip_dir=siglip_dir,
        soccermaster_repo=sm_repo,
    )
    ball_model_name = Path(yolo_sn_ball_weights).name

    ds = PublicImageDataset(sub, imgsz=1280, stride=stride)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, collate_fn=_collate_lb)

    shard_path = tmp_dir / f"snv3_{split}_rank{rank}.jsonl.gz"
    t0 = time.monotonic()
    done = 0
    with gzip.open(shard_path, "wt", encoding="utf-8", compresslevel=1) as fout:
        for local_idxs, lb_u8, sizes in dl:
            ball_preds = infer_yolo_batch(ball_model, lb_u8, sizes, device=device, conf_thres=ball_conf, iou_thres=0.70, max_det=5)
            sm_in = sm_tensor_from_letterboxed_bchw_u8(lb_u8, sizes, device=device, image_size=512)
            sm_preds = infer_soccermaster_spatial_batch(sm_model, sm_in, sizes, device=device, use_bf16=True)

            for li, bp, sp in zip(local_idxs.tolist(), ball_preds, sm_preds):
                gidx = indices[li]
                s = samples[gidx]
                gt_arr = np.asarray(s["gt_boxes"], dtype=np.float32).reshape(-1, 4)
                attrs = align_sm_attributes_to_boxes(gt_arr, ["gt"] * len(gt_arr), sp, iou_th=0.30)
                rec = {
                    "_gidx": gidx,
                    "dataset": "soccernet_v3",
                    "split": split,
                    "sample_id": s["sample_id"],
                    "game": s["game"],
                    "group": s["group"],
                    "image_path": _rel_path(s["image_path"]),
                    "width": int(s["width"]),
                    "height": int(s["height"]),
                    "num_gt_persons": len(gt_arr),
                    "ball_pseudo": _format_ball_pseudo(bp, ball_model_name, 1280, ball_conf),
                    "sm_spatial": {
                        "keypoints": sp["keypoints"],
                        "lines": sp["lines"],
                        "person_attributes": attrs,
                    },
                }
                fout.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False))
                fout.write("\n")
            done += len(local_idxs)
            if rank == 0 and (done % (batch_size * 20) == 0 or done == len(sub)):
                rate = done * world_size / max(time.monotonic() - t0, 1e-3)
                print(f"  [snv3 {split} rank0] ~{min(len(samples), done * world_size)}/{len(samples)} ({rate:.1f} img/s)", flush=True)


def run_public_soccernet_v3(args) -> None:
    out_dir = args.output_root / "soccernet_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "valid", "test"):
        final_path = out_dir / f"{split}.jsonl.gz"
        if final_path.is_file() and not args.overwrite:
            print(f"[SKIP] SoccerNet-v3 {split} already exists: {final_path}", flush=True)
            continue
        t0 = time.monotonic()
        samples = load_soccernet_v3_split(args.soccernet_root, split=split)
        print(f"\n=== Generating pseudo-labels: SoccerNet-v3 [{split}] ({len(samples)} images) ===", flush=True)
        world_size = _resolve_world_size(args.num_gpus)
        mp.spawn(
            _soccernet_v3_worker,
            args=(
                world_size,
                split,
                samples,
                args.batch_size,
                args.num_workers,
                args.ball_conf,
                tmp_dir,
                args.yolo_sn_ball_weights,
                args.soccermaster_repo,
                args.soccermaster_ckpt_dir,
                args.siglip_dir,
            ),
            nprocs=world_size,
            join=True,
        )
        merged = [None] * len(samples)
        for r in range(world_size):
            sp_path = tmp_dir / f"snv3_{split}_rank{r}.jsonl.gz"
            with gzip.open(sp_path, "rt", encoding="utf-8") as fin:
                for line in fin:
                    rec = json.loads(line)
                    gi = rec.pop("_gidx")
                    merged[gi] = rec
            sp_path.unlink()
        assert all(x is not None for x in merged), f"Missing records in SoccerNet-v3 {split}"
        _atomic_write_jsonl_gz(final_path, merged)
        print(f"  Saved {final_path} ({final_path.stat().st_size / 1e6:.2f} MB) in {time.monotonic() - t0:.1f}s", flush=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass


def _worldpose_worker(
    rank: int,
    clip_tasks: List[Tuple[str, str]],
    wp_root: Path,
    wp_gt_all_path: Path,
    out_root: Path,
    batch_size: int,
    ball_conf: float,
    overwrite: bool,
    yolo_sn_ball_weights: Path,
    sm_repo: Optional[Path],
    sm_ckpt_dir: Optional[Path],
    siglip_dir: Optional[Path],
) -> None:
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)

    todo = []
    for split, clip in clip_tasks:
        final_path = out_root / split / f"{clip}.jsonl.gz"
        if not final_path.is_file() or overwrite:
            todo.append((split, clip, final_path))
    if not todo:
        print(f"  [worldpose rank{rank}] all assigned clips already done", flush=True)
        return

    gt_all = json.loads(wp_gt_all_path.read_text(encoding="utf-8"))
    ball_model, stride = build_yolo_backend(yolo_sn_ball_weights, device=device, fp16=True)
    sm_model = build_soccermaster_spatial_model(
        device=device,
        checkpoint_dir=sm_ckpt_dir,
        siglip_dir=siglip_dir,
        soccermaster_repo=sm_repo,
    )
    ball_model_name = Path(yolo_sn_ball_weights).name

    def _load_one(path_str: str):
        bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read {path_str}")
        h, w = bgr.shape[:2]
        return preprocess_bgr_letterbox_u8(bgr, imgsz=1280, stride=stride), (h, w)

    t_start = time.monotonic()
    total_done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for c_i, (split, clip, final_path) in enumerate(todo):
            clip_gt = gt_all[split][clip]
            T = len(clip_gt)
            fdir = wp_root / "frames" / clip
            records = []
            for start in range(0, T, batch_size):
                end = min(start + batch_size, T)
                fids = list(range(start, end))
                paths = [str(fdir / f"{clip}_frame_{fi:06d}.jpg") for fi in fids]
                loaded = list(ex.map(_load_one, paths))
                lb_u8 = torch.stack([x[0] for x in loaded], dim=0)
                sizes = torch.tensor([x[1] for x in loaded], dtype=torch.int64)

                ball_preds = infer_yolo_batch(ball_model, lb_u8, sizes, device=device, conf_thres=ball_conf, iou_thres=0.70, max_det=5)
                sm_in = sm_tensor_from_letterboxed_bchw_u8(lb_u8, sizes, device=device, image_size=512)
                sm_preds = infer_soccermaster_spatial_batch(sm_model, sm_in, sizes, device=device, use_bf16=True)

                for fi, path_str, (oh, ow), bp, sp in zip(fids, paths, [x[1] for x in loaded], ball_preds, sm_preds):
                    gt_arr = np.asarray(clip_gt[fi], dtype=np.float32).reshape(-1, 4)
                    attrs = align_sm_attributes_to_boxes(gt_arr, ["gt"] * len(gt_arr), sp, iou_th=0.30)
                    records.append({
                        "dataset": "worldpose",
                        "split": split,
                        "clip": clip,
                        "frame_index": fi,
                        "sample_id": f"{clip}_frame_{fi:06d}.jpg",
                        "image_path": _rel_path(path_str),
                        "width": int(ow),
                        "height": int(oh),
                        "num_gt_persons": len(gt_arr),
                        "ball_pseudo": _format_ball_pseudo(bp, ball_model_name, 1280, ball_conf),
                        "sm_spatial": {
                            "keypoints": sp["keypoints"],
                            "lines": sp["lines"],
                            "person_attributes": attrs,
                        },
                    })
            _atomic_write_jsonl_gz(final_path, records)
            total_done += T
            if rank == 0 or (c_i + 1) == len(todo):
                rate = total_done / max(time.monotonic() - t_start, 1e-3)
                print(f"  [worldpose rank{rank}] clip {c_i + 1}/{len(todo)} {split}/{clip} ({T} fr) | rank_rate={rate:.1f} img/s", flush=True)


def run_public_worldpose(args) -> None:
    if not args.worldpose_gt_all_json.is_file():
        raise FileNotFoundError(
            f"Missing WorldPose projected GT boxes: {args.worldpose_gt_all_json}. "
            "Generate it first with: python -m soccer_recon.perception.pseudo_label_pipeline.precompute_worldpose_gt"
        )
    out_dir = args.output_root / "worldpose"
    out_dir.mkdir(parents=True, exist_ok=True)
    sa = json.loads((args.worldpose_root / "split_assignment.json").read_text(encoding="utf-8"))
    gt_all = json.loads(args.worldpose_gt_all_json.read_text(encoding="utf-8"))

    weighted_clips = []
    tot_frames = 0
    for split in ("training", "validation", "test"):
        for clip in sa["splits"][split]["clips"]:
            T = len(gt_all[split][clip])
            weighted_clips.append((T, (split, clip)))
            tot_frames += T

    world_size = _resolve_world_size(args.num_gpus)
    print(f"\n=== Generating pseudo-labels: WorldPose ({len(weighted_clips)} clips, {tot_frames:,} frames across {world_size} GPUs) ===", flush=True)
    t0 = time.monotonic()
    buckets = _lpt_assign(weighted_clips, world_size)
    ctx = mp.get_context("spawn")
    procs = []
    for r in range(world_size):
        p = ctx.Process(
            target=_worldpose_worker,
            args=(
                r,
                buckets[r],
                args.worldpose_root,
                args.worldpose_gt_all_json,
                out_dir,
                args.batch_size,
                args.ball_conf,
                args.overwrite,
                args.yolo_sn_ball_weights,
                args.soccermaster_repo,
                args.soccermaster_ckpt_dir,
                args.siglip_dir,
            ),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"WorldPose worker exited with code {p.exitcode}")
    print(f"=== WorldPose finished in {time.monotonic() - t0:.1f}s ===", flush=True)


def _issia_worker(
    rank: int,
    cam_ids: List[int],
    issia_root: Path,
    cam_configs: Dict[int, Dict],
    out_dir: Path,
    batch_size: int,
    ball_conf: float,
    overwrite: bool,
    yolo_issia_ball_weights: Path,
    sm_repo: Optional[Path],
    sm_ckpt_dir: Optional[Path],
    siglip_dir: Optional[Path],
) -> None:
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)

    todo = [cid for cid in cam_ids if overwrite or not (out_dir / f"cam{cid}.jsonl.gz").is_file()]
    if not todo:
        print(f"  [issia rank{rank}] cameras {cam_ids} already done", flush=True)
        return

    ball_model, stride = build_yolo_backend(yolo_issia_ball_weights, device=device, fp16=True)
    sm_model = build_soccermaster_spatial_model(
        device=device,
        checkpoint_dir=sm_ckpt_dir,
        siglip_dir=siglip_dir,
        soccermaster_repo=sm_repo,
    )
    ball_model_name = Path(yolo_issia_ball_weights).name

    for cid in todo:
        t0 = time.monotonic()
        cfg_cam = cam_configs[cid]
        flip = bool(cfg_cam["flip"])
        delta = int(cfg_cam["delta"])
        video_path, xgtf_path = get_issia_camera_paths(issia_root, cid)
        _, xgtf_boxes = parse_issia_xgtf_persons(xgtf_path)
        max_xgtf = max(xgtf_boxes.keys())

        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        records: List[Dict] = []
        batch_lbs: List[torch.Tensor] = []
        batch_meta: List[Tuple[int, int, List[List[float]]]] = []

        def _flush_batch() -> None:
            if not batch_lbs:
                return
            lb_u8 = torch.stack(batch_lbs, dim=0)
            sizes = torch.tensor([[h, w]] * len(batch_lbs), dtype=torch.int64)
            ball_preds = infer_yolo_batch(ball_model, lb_u8, sizes, device=device, conf_thres=ball_conf, iou_thres=0.70, max_det=5)
            sm_in = sm_tensor_from_letterboxed_bchw_u8(lb_u8, sizes, device=device, image_size=512)
            sm_preds = infer_soccermaster_spatial_batch(sm_model, sm_in, sizes, device=device, use_bf16=True)
            for (vi, xf, gtb), bp, sp in zip(batch_meta, ball_preds, sm_preds):
                gt_arr = np.asarray(gtb, dtype=np.float32).reshape(-1, 4)
                attrs = align_sm_attributes_to_boxes(gt_arr, ["gt"] * len(gt_arr), sp, iou_th=0.30)
                records.append({
                    "dataset": "issia_soccer",
                    "split": f"cam{cid}",
                    "cam_id": cid,
                    "video_frame": vi,
                    "xgtf_frame": xf,
                    "sample_id": f"cam{cid}_v{vi:04d}_gt{xf:04d}",
                    "video_path": _rel_path(video_path),
                    "width": w,
                    "height": h,
                    "alignment": {"flip": flip, "delta": delta},
                    "num_gt_persons": len(gt_arr),
                    "ball_pseudo": _format_ball_pseudo(bp, ball_model_name, 1280, ball_conf),
                    "sm_spatial": {
                        "keypoints": sp["keypoints"],
                        "lines": sp["lines"],
                        "person_attributes": attrs,
                    },
                })
            batch_lbs.clear()
            batch_meta.clear()

        vidx = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            xgtf_fr = vidx - delta
            if vidx >= 397 and xgtf_fr <= max_xgtf:
                if flip:
                    frame_bgr = cv2.flip(frame_bgr, 1)
                batch_lbs.append(preprocess_bgr_letterbox_u8(frame_bgr, imgsz=1280, stride=stride))
                gt_b = clamp_boxes(xgtf_boxes.get(xgtf_fr, []), w, h)
                batch_meta.append((vidx, xgtf_fr, gt_b))
                if len(batch_lbs) == batch_size:
                    _flush_batch()
            vidx += 1
        cap.release()
        _flush_batch()

        final_path = out_dir / f"cam{cid}.jsonl.gz"
        _atomic_write_jsonl_gz(final_path, records)
        print(
            f"  [ISSIA cam{cid}] saved {len(records)} frames -> {final_path.name} "
            f"({final_path.stat().st_size / 1e6:.2f} MB) in {time.monotonic() - t0:.1f}s",
            flush=True,
        )


def run_public_issia(args) -> None:
    if not args.issia_alignment_json.is_file():
        raise FileNotFoundError(
            f"Missing ISSIA alignment file: {args.issia_alignment_json}. "
            "Generate it first with: python -m soccer_recon.perception.pseudo_label_pipeline.verify_issia_alignment"
        )
    out_dir = args.output_root / "issia_soccer"
    out_dir.mkdir(parents=True, exist_ok=True)
    align_data = json.loads(args.issia_alignment_json.read_text(encoding="utf-8"))
    cam_configs = {int(k): v["best"] for k, v in align_data.items()}

    n_procs = _resolve_world_size(args.num_gpus, max_gpus=6)
    print(f"\n=== Generating pseudo-labels: ISSIA-Soccer (cam1..6, vidx>=397, {n_procs} GPUs) ===", flush=True)
    t0 = time.monotonic()
    cam_groups = [[] for _ in range(n_procs)]
    for i, cid in enumerate(range(1, 7)):
        cam_groups[i % n_procs].append(cid)
    ctx = mp.get_context("spawn")
    procs = []
    for r in range(n_procs):
        p = ctx.Process(
            target=_issia_worker,
            args=(
                r,
                cam_groups[r],
                args.issia_root,
                cam_configs,
                out_dir,
                args.batch_size,
                args.ball_conf,
                args.overwrite,
                args.yolo_issia_ball_weights,
                args.soccermaster_repo,
                args.soccermaster_ckpt_dir,
                args.siglip_dir,
            ),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"ISSIA worker exited with code {p.exitcode}")
    print(f"=== ISSIA-Soccer finished in {time.monotonic() - t0:.1f}s ===", flush=True)


# ---------------------------------------------------------------------------
# DATA/SELF WORKER (optional local Dual-View Broadcast segments)
# ---------------------------------------------------------------------------
def _self_worker(
    rank: int,
    seq_tasks: List[Dict],
    self_seg_root: Path,
    out_root: Path,
    batch_size: int,
    overwrite: bool,
    yolo11x_weights: Path,
    sm_repo: Optional[Path],
    sm_ckpt_dir: Optional[Path],
    siglip_dir: Optional[Path],
) -> None:
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)

    todo = []
    for seq in seq_tasks:
        sp_dir = {"train": "train", "val": "validation", "test": "test"}[seq["split"]]
        final_path = out_root / sp_dir / f"{seq['sequence_id']}.jsonl.gz"
        if not final_path.is_file() or overwrite:
            todo.append((seq, sp_dir, final_path))

    if not todo:
        print(f"  [self rank{rank}] all {len(seq_tasks)} assigned sequences already complete", flush=True)
        return

    total_frames_assigned = sum(int(s[0]["counts"]["frames"]) for s in todo)
    print(f"  [self rank{rank}] starting {len(todo)}/{len(seq_tasks)} sequences ({total_frames_assigned:,} frames)", flush=True)

    yolo11x, stride = build_yolo_backend(yolo11x_weights, device=device, fp16=True)
    sm_model = build_soccermaster_spatial_model(
        device=device,
        checkpoint_dir=sm_ckpt_dir,
        siglip_dir=siglip_dir,
        soccermaster_repo=sm_repo,
    )

    def _load_frame(item: Tuple[Path, Path]):
        ip, jp = item
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read {ip}")
        h, w = bgr.shape[:2]
        lb_u8 = preprocess_bgr_letterbox_u8(bgr, imgsz=1280, stride=stride)
        jd = json.loads(jp.read_text(encoding="utf-8"))
        return lb_u8, (h, w), jd

    t0 = time.monotonic()
    frames_done = 0
    refs_added_total = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        for s_idx, (seq, sp_dir, final_path) in enumerate(todo):
            sdir = self_seg_root / sp_dir / seq["sequence_id"]
            sq_meta = json.loads((sdir / "sequence.json").read_text(encoding="utf-8"))
            frame_ids = sq_meta["frame_ids"]
            records = []

            for start in range(0, len(frame_ids), batch_size):
                end = min(start + batch_size, len(frame_ids))
                fids_batch = frame_ids[start:end]
                io_items = [(sdir / f"{fi:011d}.jpg", sdir / f"{fi:011d}.json") for fi in fids_batch]
                loaded = list(ex.map(_load_frame, io_items))

                lb_u8 = torch.stack([x[0] for x in loaded], dim=0)
                sizes = torch.tensor([x[1] for x in loaded], dtype=torch.int64)

                yolo_preds = infer_yolo_batch(
                    yolo11x, lb_u8, sizes, device=device, conf_thres=0.15, iou_thres=0.70, classes=[0], max_det=100
                )
                sm_in = sm_tensor_from_letterboxed_bchw_u8(lb_u8, sizes, device=device, image_size=512)
                sm_preds = infer_soccermaster_spatial_batch(sm_model, sm_in, sizes, device=device, use_bf16=True)

                for fi, (_, (oh, ow), jd), yp, sp in zip(fids_batch, loaded, yolo_preds, sm_preds):
                    ex_players = [
                        o["bbox_xyxy_px"] for o in jd["annotations_2d"]["objects"] if o["class_id"] == 1
                    ]
                    ex_arr = np.asarray(ex_players, dtype=np.float32).reshape(-1, 4)
                    cam = jd["camera"] if jd.get("camera_valid") and jd.get("camera") else None

                    referees_added = gate_self_referees_scheme_a(
                        existing_players_xyxy=ex_arr,
                        yolo_boxes=yp["boxes"],
                        yolo_scores=yp["scores"],
                        sm_pred=sp,
                        width=int(ow),
                        height=int(oh),
                        self_camera=cam,
                    )
                    refs_added_total += len(referees_added)

                    if len(referees_added) > 0:
                        ref_arr = np.asarray([r["bbox_xyxy"] for r in referees_added], dtype=np.float32).reshape(-1, 4)
                        all_boxes = np.concatenate([ex_arr, ref_arr], axis=0) if len(ex_arr) > 0 else ref_arr
                        all_sources = ["self_player"] * len(ex_arr) + ["yolo11x_referee"] * len(ref_arr)
                    else:
                        all_boxes = ex_arr
                        all_sources = ["self_player"] * len(ex_arr)

                    attrs = align_sm_attributes_to_boxes(all_boxes, all_sources, sp, iou_th=0.30)

                    records.append({
                        "dataset": "self",
                        "split": seq["split"],
                        "sequence_id": seq["sequence_id"],
                        "match_key": seq["match_key"],
                        "frame_id": int(fi),
                        "is_center": bool(jd.get("is_center", False)),
                        "image_path": _rel_path(sdir / f"{fi:011d}.jpg"),
                        "width": int(ow),
                        "height": int(oh),
                        "self_existing_players_count": len(ex_arr),
                        "self_referees_added": referees_added,
                        "sm_spatial": {
                            "keypoints": sp["keypoints"],
                            "lines": sp["lines"],
                            "person_attributes": attrs,
                        },
                    })

            _atomic_write_jsonl_gz(final_path, records)
            frames_done += len(frame_ids)
            if (s_idx + 1) % 5 == 0 or (s_idx + 1) == len(todo):
                dt = max(time.monotonic() - t0, 1e-3)
                rate = frames_done / dt
                eta_min = (total_frames_assigned - frames_done) / max(rate, 1e-3) / 60.0
                print(
                    f"  [self rank{rank}] seq {s_idx + 1}/{len(todo)} | frames {frames_done:,}/{total_frames_assigned:,} "
                    f"({rate:.1f} img/s, ETA {eta_min:.1f}m) | refs_added={refs_added_total:,} ({refs_added_total / max(frames_done, 1):.2f}/fr)",
                    flush=True,
                )


def run_self_dataset(args) -> None:
    out_dir = args.output_root / "self"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.self_seg_root / "summary.json").read_text(encoding="utf-8"))
    seqs = summary["sequences"]
    weighted = [(int(s["counts"]["frames"]), s) for s in seqs]
    tot_frames = sum(w for w, _ in weighted)

    world_size = _resolve_world_size(args.num_gpus)
    buckets = _lpt_assign(weighted, world_size)
    bucket_loads = [sum(int(s["counts"]["frames"]) for s in b) for b in buckets]
    print(f"\n=== Generating pseudo-labels: data/self ({len(seqs)} sequences, {tot_frames:,} frames across {world_size} GPUs) ===", flush=True)
    print(f"  LPT per-GPU frame balance: min={min(bucket_loads):,}, max={max(bucket_loads):,}", flush=True)

    t0 = time.monotonic()
    ctx = mp.get_context("spawn")
    procs = []
    for r in range(world_size):
        p = ctx.Process(
            target=_self_worker,
            args=(
                r,
                buckets[r],
                args.self_seg_root,
                out_dir,
                args.batch_size,
                args.overwrite,
                args.yolo11x_weights,
                args.soccermaster_repo,
                args.soccermaster_ckpt_dir,
                args.siglip_dir,
            ),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"data/self worker exited with code {p.exitcode}")
    print(f"=== data/self finished in {(time.monotonic() - t0) / 60.0:.1f} min ===", flush=True)


# ---------------------------------------------------------------------------
# SUMMARIZE & AUDIT ALL OUTPUTS
# ---------------------------------------------------------------------------
def mode_summarize(args) -> Dict:
    out_root = args.output_root
    sm_ckpt_dir = args.soccermaster_ckpt_dir or DEFAULT_SM_CKPT_DIR
    report: Dict = {"datasets": {}, "checkpoints": {}}
    for name, p in (
        ("yolo-sn-ball-opt.pt", args.yolo_sn_ball_weights),
        ("yolo-issia-ball-opt.pt", args.yolo_issia_ball_weights),
        ("yolo11x.pt", args.yolo11x_weights),
        ("backbone.pt", sm_ckpt_dir / "backbone.pt"),
        ("SoccerNetGSR_Detection.pt", sm_ckpt_dir / "SoccerNetGSR_Detection.pt"),
        ("KeypointsDetection.pt", sm_ckpt_dir / "KeypointsDetection.pt"),
        ("LinesDetection.pt", sm_ckpt_dir / "LinesDetection.pt"),
    ):
        if p.is_file():
            report["checkpoints"][name] = {"path": _rel_path(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}

    def audit_files(files: List[Path], is_self: bool = False) -> Dict:
        n_files = 0
        n_frames = 0
        n_bytes = 0
        ball_ge01 = 0
        ball_ge025 = 0
        ball_ge05 = 0
        kp_frames = 0
        kp_tot = 0
        ln_frames = 0
        ln_tot = 0
        attr_tot = 0
        jn_valid = 0
        role_cnt = Counter()
        refs_added_tot = 0
        refs_frames = 0
        gate_cnt = Counter()

        for fp in files:
            n_files += 1
            n_bytes += fp.stat().st_size
            with gzip.open(fp, "rt", encoding="utf-8") as fin:
                for line in fin:
                    d = json.loads(line)
                    n_frames += 1
                    bp = d.get("ball_pseudo")
                    if bp is not None and bp.get("best") is not None:
                        sc = bp["best"]["score"]
                        if sc >= 0.10:
                            ball_ge01 += 1
                        if sc >= 0.25:
                            ball_ge025 += 1
                        if sc >= 0.50:
                            ball_ge05 += 1
                    sp = d["sm_spatial"]
                    kps = sp["keypoints"]
                    lns = sp["lines"]
                    if kps:
                        kp_frames += 1
                        kp_tot += len(kps)
                    if lns:
                        ln_frames += 1
                        ln_tot += len(lns)
                    for a in sp["person_attributes"]:
                        attr_tot += 1
                        role_cnt[str(a["role"])] += 1
                        if a["jersey_number"] is not None:
                            jn_valid += 1
                    if is_self:
                        ra = d.get("self_referees_added", [])
                        if ra:
                            refs_frames += 1
                            refs_added_tot += len(ra)
                            for r in ra:
                                gate_cnt[r.get("gate_source", "unknown")] += 1

        res = {
            "files": n_files,
            "frames": n_frames,
            "size_mb": round(n_bytes / 1e6, 2),
            "frames_with_keypoints": kp_frames,
            "avg_keypoints_per_frame": round(kp_tot / max(n_frames, 1), 2),
            "frames_with_lines": ln_frames,
            "avg_lines_per_frame": round(ln_tot / max(n_frames, 1), 2),
            "aligned_person_attributes": attr_tot,
            "valid_jersey_numbers": jn_valid,
            "role_counts": dict(role_cnt),
        }
        if not is_self:
            res.update({
                "ball_detected_ge010": ball_ge01,
                "ball_rate_ge010": round(ball_ge01 / max(n_frames, 1), 4),
                "ball_detected_ge025": ball_ge025,
                "ball_rate_ge025": round(ball_ge025 / max(n_frames, 1), 4),
                "ball_detected_ge050": ball_ge05,
                "ball_rate_ge050": round(ball_ge05 / max(n_frames, 1), 4),
            })
        else:
            res.update({
                "frames_with_added_referees": refs_frames,
                "frame_rate_with_added_referees": round(refs_frames / max(n_frames, 1), 4),
                "total_referees_added": refs_added_tot,
                "avg_referees_added_per_frame": round(refs_added_tot / max(n_frames, 1), 3),
                "referee_gate_sources": dict(gate_cnt),
            })
        return res

    for ds_name in ("soccernet_v3", "issia_soccer", "worldpose", "self"):
        ddir = out_root / ds_name
        if not ddir.is_dir():
            continue
        files = sorted(ddir.rglob("*.jsonl.gz"))
        if not files:
            continue
        print(f"Auditing {ds_name} ({len(files)} files)...", flush=True)
        by_split = {}
        if ds_name == "soccernet_v3":
            for sp in ("train", "valid", "test"):
                fp = ddir / f"{sp}.jsonl.gz"
                if fp.is_file():
                    by_split[sp] = audit_files([fp], is_self=False)
        elif ds_name == "issia_soccer":
            by_split["all_cam1_6"] = audit_files(files, is_self=False)
        elif ds_name == "worldpose":
            for sp in ("training", "validation", "test"):
                sp_files = sorted((ddir / sp).glob("*.jsonl.gz")) if (ddir / sp).is_dir() else []
                if sp_files:
                    by_split[sp] = audit_files(sp_files, is_self=False)
        elif ds_name == "self":
            for sp in ("train", "validation", "test"):
                sp_files = sorted((ddir / sp).glob("*.jsonl.gz")) if (ddir / sp).is_dir() else []
                if sp_files:
                    by_split[sp] = audit_files(sp_files, is_self=True)
        report["datasets"][ds_name] = by_split

    manifest = {
        "schema_version": 1,
        "pitch_keypoints_57_world_centered_xy_m": KP_WORLD_57_CENTERED.round(3).tolist(),
        "pitch_lines_23_names": PITCH_LINES_23,
        "role_mapping": ID2ROLE,
        "scheme_a_self_referee_config": {
            "yolo_weights": Path(args.yolo11x_weights).name,
            "yolo_imgsz": 1280,
            "yolo_conf_th": 0.15,
            "existing_player_overlap_iou_max": 0.30,
            "sm_conf_th": 0.50,
            "sm_match_iou_min": 0.30,
            "sm_exclude_roles": ["other", "ball"],
            "pitch_x_limit_m": 55.5,
            "pitch_y_limit_m": 36.5,
            "no_geometry_fallback": "sm_role == 'referee' and sm_score >= 0.60 and yolo_score >= 0.35",
        },
        **report,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved verified manifest -> {manifest_path}", flush=True)
    print(json.dumps(report["datasets"], indent=2, ensure_ascii=False), flush=True)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["verify", "public", "public-snv3", "public-wp", "public-issia", "self", "summarize"],
        required=True,
    )
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ball-conf", type=float, default=0.10)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--soccernet-root", type=Path, default=DEFAULT_SOCCERNET_V3_ROOT)
    parser.add_argument("--worldpose-root", type=Path, default=DEFAULT_WORLDPOSE_ROOT)
    parser.add_argument("--worldpose-gt-all-json", type=Path, default=DEFAULT_WP_GT_ALL_JSON)
    parser.add_argument("--issia-root", type=Path, default=DEFAULT_ISSIA_ROOT)
    parser.add_argument("--issia-alignment-json", type=Path, default=DEFAULT_ISSIA_ALIGN_JSON)
    parser.add_argument("--self-seg-root", type=Path, default=DEFAULT_SELF_SEG_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--soccermaster-repo", type=Path, default=None)
    parser.add_argument("--soccermaster-ckpt-dir", type=Path, default=None)
    parser.add_argument("--siglip-dir", type=Path, default=None)
    parser.add_argument("--yolo11x-weights", type=Path, default=DEFAULT_YOLO11X_PT)
    parser.add_argument("--yolo-sn-ball-weights", type=Path, default=DEFAULT_YOLO_SN_BALL_PT)
    parser.add_argument("--yolo-issia-ball-weights", type=Path, default=DEFAULT_YOLO_ISSIA_BALL_PT)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "verify":
        mode_verify(args)
    elif args.mode == "public":
        run_public_issia(args)
        run_public_soccernet_v3(args)
        run_public_worldpose(args)
    elif args.mode == "public-snv3":
        run_public_soccernet_v3(args)
    elif args.mode == "public-wp":
        run_public_worldpose(args)
    elif args.mode == "public-issia":
        run_public_issia(args)
    elif args.mode == "self":
        run_self_dataset(args)
    elif args.mode == "summarize":
        mode_summarize(args)


if __name__ == "__main__":
    main()
