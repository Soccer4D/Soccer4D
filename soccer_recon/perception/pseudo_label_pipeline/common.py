#!/usr/bin/env python3
"""Shared model builders, GPU preprocessing, SoccerMaster Spatial decoders,
and Scheme-A referee gating utilities for unified pseudo-label generation.
"""
from __future__ import annotations

import hashlib
import importlib.machinery
import inspect
import os
import sys
import types
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE_DIR = Path(__file__).resolve().parents[3]
ULTRA_REPO_DIR = WORKSPACE_DIR / "third_party/ultralytics"


def _first_existing(candidates: Sequence[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def _default_sm_code_dir() -> Path:
    env_root = os.environ.get("SOCCER4D_SOCCERMASTER_ROOT")
    if env_root:
        p = Path(env_root).expanduser().resolve()
        if (p / "codes/SoccerMaster").is_dir():
            return p / "codes/SoccerMaster"
        return p
    return WORKSPACE_DIR / "third_party/SoccerMaster/codes/SoccerMaster"


DEFAULT_SM_CODE_DIR = _default_sm_code_dir()
DEFAULT_SM_CKPT_DIR = (
    Path(os.environ["SOCCER4D_SOCCERMASTER_CKPT_DIR"]).expanduser().resolve()
    if os.environ.get("SOCCER4D_SOCCERMASTER_CKPT_DIR")
    else _first_existing([
        WORKSPACE_DIR / "weights/soccermaster",
        WORKSPACE_DIR / "weights/SoccerMaster",
        DEFAULT_SM_CODE_DIR / "pretrained_models/SoccerMaster",
    ])
)
DEFAULT_SIGLIP_DIR = (
    Path(os.environ["SOCCER4D_SIGLIP_DIR"]).expanduser().resolve()
    if os.environ.get("SOCCER4D_SIGLIP_DIR")
    else _first_existing([
        WORKSPACE_DIR / "weights/siglip2-large-patch16-512",
        DEFAULT_SM_CODE_DIR / "pretrained_models/google/siglip2-large-patch16-512",
        WORKSPACE_DIR / "outputs/cache/siglip2_cfg",
    ])
)
DEFAULT_YOLO11X_PT = _first_existing([
    WORKSPACE_DIR / "weights/yolo11x.pt",
    ULTRA_REPO_DIR / "pretrained_models/yolo11x.pt",
])
DEFAULT_YOLO_SN_BALL_PT = _first_existing([
    WORKSPACE_DIR / "weights/yolo-sn-ball-opt.pt",
    ULTRA_REPO_DIR / "pretrained_models/yolo-sn-ball-opt.pt",
])
DEFAULT_YOLO_ISSIA_BALL_PT = _first_existing([
    WORKSPACE_DIR / "weights/yolo-issia-ball-opt.pt",
    ULTRA_REPO_DIR / "pretrained_models/yolo-issia-ball-opt.pt",
])

# Official SoccerMaster attribute label tables (data/soccernet_gsr_detection.py)
ID2ROLE = {0: "ball", 1: "goalkeeper", 2: "other", 3: "player", 4: "referee", 5: None}
# jn_holistic: 0..99 -> int jersey number, 100 -> None
# digit_head: 0..8 -> digits 1..9, 9 -> None
# digit_tail: 0..9 -> digits 0..9, 10 -> None

# 57 pitch keypoints world coords in [0..105] x [0..68] (from KeypointsDB)
_KP_WORLD_57 = np.asarray(
    [
        [0.0, 0.0], [52.5, 0.0], [105.0, 0.0], [0.0, 13.84], [16.5, 13.84], [88.5, 13.84],
        [105.0, 13.84], [0.0, 24.84], [5.5, 24.84], [99.5, 24.84], [105.0, 24.84],
        [0.0, 30.34], [0.0, 30.34], [105.0, 30.34], [105.0, 30.34], [0.0, 37.66],
        [0.0, 37.66], [105.0, 37.66], [105.0, 37.66], [0.0, 43.16], [5.5, 43.16],
        [99.5, 43.16], [105.0, 43.16], [0.0, 54.16], [16.5, 54.16], [88.5, 54.16],
        [105.0, 54.16], [0.0, 68.0], [52.5, 68.0], [105.0, 68.0], [16.5, 26.68],
        [52.5, 24.85], [88.5, 26.68], [16.5, 41.31], [52.5, 43.15], [88.5, 41.31],
        [19.99, 32.29], [43.68, 31.53], [61.31, 31.53], [85.0, 32.29], [19.99, 35.7],
        [43.68, 36.46], [61.31, 36.46], [85.0, 35.7], [11.0, 34.0], [16.5, 34.0],
        [20.15, 34.0], [46.03, 27.53], [58.97, 27.53], [43.35, 34.0], [52.5, 34.0],
        [61.5, 34.0], [46.03, 40.47], [58.97, 40.47], [84.85, 34.0], [88.5, 34.0],
        [94.0, 34.0],
    ],
    dtype=np.float64,
)
# Goal crossbar keypoints (z=2.44m, NOT on ground plane z=0): indices 11, 14, 15, 18
GOAL_CROSSBAR_KP_IDS = frozenset({11, 14, 15, 18})
# Ground-plane centered world coords in [-52.5, 52.5] x [-34.0, 34.0]
KP_WORLD_57_CENTERED = _KP_WORLD_57 - np.array([52.5, 34.0], dtype=np.float64)

PITCH_LINES_23 = [
    "Big rect. left bottom",
    "Big rect. left main",
    "Big rect. left top",
    "Big rect. right bottom",
    "Big rect. right main",
    "Big rect. right top",
    "Goal left crossbar",
    "Goal left post left ",
    "Goal left post right",
    "Goal right crossbar",
    "Goal right post left",
    "Goal right post right",
    "Middle line",
    "Side line bottom",
    "Side line left",
    "Side line right",
    "Side line top",
    "Small rect. left bottom",
    "Small rect. left main",
    "Small rect. left top",
    "Small rect. right bottom",
    "Small rect. right main",
    "Small rect. right top",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_soccermaster_code_dir(soccermaster_repo: Optional[Path | str] = None) -> Path:
    """Resolve the SoccerMaster ``codes/SoccerMaster`` directory from an explicit flag,
    ``SOCCER4D_SOCCERMASTER_ROOT``, or ``third_party/SoccerMaster/codes/SoccerMaster``.
    """
    candidates: List[Path] = []
    if soccermaster_repo is not None:
        p = Path(soccermaster_repo).expanduser().resolve()
        candidates.extend([p / "codes/SoccerMaster", p])
    else:
        candidates.extend([
            DEFAULT_SM_CODE_DIR,
            WORKSPACE_DIR / "third_party/SoccerMaster/codes/SoccerMaster",
            WORKSPACE_DIR / "third_party/SoccerMaster",
        ])

    for cand in candidates:
        if (cand / "models/multi_task.py").is_file() and (cand / "configs/pretrain.yaml").is_file():
            return cand

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "SoccerMaster source directory not found. Checked: "
        f"{searched}. Clone the official SoccerMaster repository into "
        f"'{WORKSPACE_DIR / 'third_party/SoccerMaster'}' or pass --soccermaster-repo / "
        "set SOCCER4D_SOCCERMASTER_ROOT."
    )


def ensure_siglip_config(cfg_dir: Path) -> Path:
    """Ensure a SigLIP2-Large-512 ``config.json`` exists for config-only backbone init.

    When full ``google/siglip2-large-patch16-512`` weights are already present in
    ``cfg_dir``, the directory is returned unchanged.
    """
    cfg_dir = Path(cfg_dir)
    cfg_file = cfg_dir / "config.json"
    if cfg_file.is_file():
        return cfg_dir
    from transformers import SiglipConfig

    cfg_dir.mkdir(parents=True, exist_ok=True)
    SiglipConfig(
        vision_config={
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_channels": 3,
            "image_size": 512,
            "patch_size": 16,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
        },
        text_config={
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "vocab_size": 256000,
        },
    ).save_pretrained(cfg_dir)
    return cfg_dir


def _ensure_ultralytics():
    if ULTRA_REPO_DIR.is_dir() and str(ULTRA_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(ULTRA_REPO_DIR))
    import ultralytics

    if not hasattr(ultralytics, "__version__"):
        raise RuntimeError(f"Ultralytics namespace shadowed: {ultralytics}")
    from ultralytics.data.augment import LetterBox
    from ultralytics.nn.autobackend import AutoBackend
    from ultralytics.utils import nms, ops

    return LetterBox, AutoBackend, nms, ops


def _ms_deform_attn_forward_pytorch(
    value: torch.Tensor,
    value_spatial_shapes: torch.Tensor,
    value_level_start_index: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    im2col_step: int,
) -> torch.Tensor:
    """Pure-PyTorch fallback for Deformable DETR inference when the CUDA extension is not compiled."""
    del value_level_start_index, im2col_step
    n_bs, _, n_heads, d_head = value.shape
    _, l_q, _, n_levels, n_points, _ = sampling_locations.shape
    shapes = [(int(h), int(w)) for h, w in value_spatial_shapes.tolist()]
    value_list = value.split([h * w for h, w in shapes], dim=1)
    sampling_grids = 2.0 * sampling_locations - 1.0
    sampling_value_list = []
    for lid, (h, w) in enumerate(shapes):
        value_l = value_list[lid].flatten(2).transpose(1, 2).reshape(n_bs * n_heads, d_head, h, w)
        sampling_grid_l = sampling_grids[:, :, :, lid].transpose(1, 2).flatten(0, 1)
        sampling_value_l = F.grid_sample(
            value_l,
            sampling_grid_l,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampling_value_list.append(sampling_value_l)
    attn = attention_weights.transpose(1, 2).reshape(n_bs * n_heads, 1, l_q, n_levels * n_points)
    out = (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attn).sum(-1).view(n_bs, n_heads * d_head, l_q)
    return out.transpose(1, 2).contiguous()


def _ensure_ms_deform_attn(sm_code_dir: Path) -> None:
    if "MultiScaleDeformableAttention" in sys.modules:
        return
    try:
        __import__("MultiScaleDeformableAttention")
    except ImportError:
        warnings.warn(
            "Compiled MultiScaleDeformableAttention CUDA op not found; falling back to pure-PyTorch "
            "F.grid_sample inference. For faster throughput, compile the CUDA op in "
            f"'{sm_code_dir / 'models/deformable_detr/ops'}' (bash make.sh).",
            RuntimeWarning,
            stacklevel=2,
        )
        msda = types.ModuleType("MultiScaleDeformableAttention")
        msda.__spec__ = importlib.machinery.ModuleSpec("MultiScaleDeformableAttention", None)
        msda.ms_deform_attn_forward = _ms_deform_attn_forward_pytorch
        sys.modules["MultiScaleDeformableAttention"] = msda


def _import_soccermaster_modules(sm_code_dir: Path):
    # SoccerMaster's optional video caption code imports decord at import time on some checkouts.
    if "decord" not in sys.modules:
        try:
            __import__("decord")
        except ImportError:
            dec = types.ModuleType("decord")
            dec.__spec__ = importlib.machinery.ModuleSpec("decord", None)
            dec.VideoReader = None
            dec.bridge = types.SimpleNamespace(set_bridge=lambda *a, **kw: None)
            sys.modules["decord"] = dec

    _ensure_ms_deform_attn(sm_code_dir)

    for p in (sm_code_dir, sm_code_dir / "sn_calibration/src"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from configs.util import load_super_config, yaml_to_dict
    from models.multi_task import MultiTaskingModel

    return load_super_config, yaml_to_dict, MultiTaskingModel


def build_soccermaster_spatial_model(
    device: str = "cuda:0",
    checkpoint_dir: Optional[Path | str] = None,
    siglip_dir: Optional[Path | str] = None,
    soccermaster_repo: Optional[Path | str] = None,
    config_path: Optional[Path | str] = None,
    heads: Sequence[str] = ("SoccerNetGSR_Detection", "LinesDetection", "KeypointsDetection"),
):
    """Load SoccerMaster with the requested spatial heads (strict=True):
    - ``SoccerNetGSR_Detection`` (role/jersey attributes & Scheme-A gating)
    - ``KeypointsDetection`` (57 pitch keypoints)
    - ``LinesDetection`` (23 pitch lines)
    """
    sm_code_dir = resolve_soccermaster_code_dir(soccermaster_repo)
    load_super_config, yaml_to_dict, MultiTaskingModel = _import_soccermaster_modules(sm_code_dir)

    cfg_path = Path(config_path) if config_path is not None else (sm_code_dir / "configs/pretrain.yaml")
    ckpt_dir = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else _first_existing([DEFAULT_SM_CKPT_DIR, sm_code_dir / "pretrained_models/SoccerMaster"])
    )
    siglip_path = (
        Path(siglip_dir)
        if siglip_dir is not None
        else _first_existing([
            DEFAULT_SIGLIP_DIR,
            sm_code_dir / "pretrained_models/google/siglip2-large-patch16-512",
            WORKSPACE_DIR / "outputs/cache/siglip2_cfg",
        ])
    )
    siglip_path = ensure_siglip_config(siglip_path)

    old_cwd = os.getcwd()
    try:
        os.chdir(str(sm_code_dir))
        cfg = yaml_to_dict(str(cfg_path))
        cfg = load_super_config(cfg, cfg.get("SUPER_CONFIG_PATH"))
    finally:
        os.chdir(old_cwd)

    cfg["CKPT_PATH"] = str(siglip_path)
    cfg["TEXT_ENCODER_CKPT_PATH"] = str(siglip_path)
    cfg["LOAD_TEXT_ENCODER"] = False
    cfg["INIT_FROM_CONFIG_ONLY"] = True
    cfg["DATASETS_TO_HEADS"] = {"SoccerNetGSR_Detection": list(heads)}
    cfg["DEVICE"] = device

    model = MultiTaskingModel(config=cfg, logger=None)

    backbone_path = ckpt_dir / "backbone.pt"
    if not backbone_path.is_file():
        raise FileNotFoundError(f"Missing SoccerMaster backbone checkpoint: {backbone_path}")
    b_sd = torch.load(backbone_path, map_location="cpu", weights_only=True)
    if hasattr(model, "_interpolate_pos_embed_if_needed"):
        b_sd = model._interpolate_pos_embed_if_needed(b_sd, logger=None)
    b_res = model.backbone.vision_model.load_state_dict(b_sd, strict=True)
    if b_res.missing_keys or b_res.unexpected_keys:
        raise RuntimeError(f"Backbone load mismatch: {b_res}")

    for head_name in heads:
        hp = ckpt_dir / f"{head_name}.pt"
        if not hp.is_file():
            raise FileNotFoundError(f"Missing SoccerMaster head checkpoint: {hp}")
        h_sd = torch.load(hp, map_location="cpu", weights_only=True)
        h_res = model.multi_task_head[head_name].load_state_dict(h_sd, strict=True)
        if h_res.missing_keys or h_res.unexpected_keys:
            raise RuntimeError(f"Head {head_name} load mismatch: {h_res}")

    model.eval().to(device)
    return model


def build_yolo_backend(
    weights_path: Path | str,
    device: str = "cuda:0",
    fp16: bool = True,
    channels_last: bool = True,
) -> Tuple[object, int]:
    """Load fused Ultralytics AutoBackend for YOLO detection."""
    _, AutoBackend, _, _ = _ensure_ultralytics()
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing YOLO checkpoint: {weights_path}")
    dev = torch.device(device)
    use_fp16 = bool(fp16 and dev.type == "cuda")
    kwargs = {
        "model": str(weights_path),
        "device": dev,
        "dnn": False,
        "data": None,
        "fp16": use_fp16,
        "fuse": True,
        "verbose": False,
    }
    if "channels_last" in inspect.signature(AutoBackend.__init__).parameters:
        kwargs["channels_last"] = channels_last
    backend = AutoBackend(**kwargs)
    backend.eval()
    stride = max(int(backend.stride), 32)
    return backend, stride


def preprocess_bgr_letterbox_u8(bgr: np.ndarray, imgsz: int = 1280, stride: int = 32) -> torch.Tensor:
    """Ultralytics LetterBox(auto=True, stride=stride) -> uint8 RGB [3, H_in, W_in]."""
    LetterBox, _, _, _ = _ensure_ultralytics()
    lb = LetterBox((imgsz, imgsz), auto=True, scale_fill=False, stride=stride)
    im = lb(image=bgr)
    im = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1), dtype=np.uint8)
    return torch.from_numpy(im)


def preprocess_bgr_for_sm_u8(bgr: np.ndarray) -> torch.Tensor:
    """Return raw RGB uint8 [3, H, W] for fast GPU bicubic resize to 512x512."""
    rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1), dtype=np.uint8)
    return torch.from_numpy(rgb)


def sm_tensor_from_rgb_bchw_u8(rgb_bchw_u8: torch.Tensor, device: str, image_size: int = 512) -> torch.Tensor:
    """Exact GPU equivalent of SoccerMaster eval transform:
    float/255 -> bicubic(512,512, antialias=True) -> clamp(0,1) -> Normalize(0.5, 0.5).
    """
    t = rgb_bchw_u8.to(device, non_blocking=True).float().div_(255.0)
    t = F.interpolate(t, size=(image_size, image_size), mode="bicubic", align_corners=False, antialias=True)
    t = t.clamp_(0.0, 1.0)
    t = t.sub_(0.5).div_(0.5)
    return t


def sm_tensor_from_letterboxed_bchw_u8(
    lb_bchw_u8: torch.Tensor,
    orig_shapes_hw: torch.Tensor,
    device: str,
    image_size: int = 512,
) -> torch.Tensor:
    """Fast GPU crop of letterbox padding + bicubic resize to [B, 3, 512, 512] normalized [-1, 1].
    Works when all frames in a batch share the exact same letterbox crop (e.g. 16:9 1920x1080 / 1280x720
    -> 720x1280 inside 736x1280), or falls back to per-sample unpad when aspect ratios differ.
    """
    _, _, H_in, W_in = lb_bchw_u8.shape
    t_gpu = lb_bchw_u8.to(device, non_blocking=True)
    hw_list = orig_shapes_hw.tolist()

    crops = []
    for oh, ow in hw_list:
        r = min(H_in / oh, W_in / ow)
        nw = int(round(ow * r))
        nh = int(round(oh * r))
        dw = (W_in - nw) / 2.0
        dh = (H_in - nh) / 2.0
        top = int(round(dh - 0.1))
        left = int(round(dw - 0.1))
        crops.append((top, left, nh, nw))

    if len(set(crops)) == 1:
        top, left, nh, nw = crops[0]
        sub = t_gpu[:, :, top : top + nh, left : left + nw].float().div_(255.0)
        out = F.interpolate(sub, size=(image_size, image_size), mode="bicubic", align_corners=False, antialias=True)
        return out.clamp_(0.0, 1.0).sub_(0.5).div_(0.5)

    out_list = []
    for i, (top, left, nh, nw) in enumerate(crops):
        sub = t_gpu[i : i + 1, :, top : top + nh, left : left + nw].float().div_(255.0)
        r_i = F.interpolate(sub, size=(image_size, image_size), mode="bicubic", align_corners=False, antialias=True)
        out_list.append(r_i)
    return torch.cat(out_list, dim=0).clamp_(0.0, 1.0).sub_(0.5).div_(0.5)


@torch.no_grad()
def infer_yolo_batch(
    backend,
    imgs_bchw_u8: torch.Tensor,
    orig_shapes_hw: torch.Tensor,
    device: str,
    conf_thres: float = 0.10,
    iou_thres: float = 0.70,
    classes: Optional[List[int]] = None,
    max_det: int = 100,
) -> List[Dict[str, np.ndarray]]:
    """Run batched YOLO inference + official Ultralytics NMS + scale_boxes."""
    _, _, nms, ops = _ensure_ultralytics()
    dtype = torch.float16 if getattr(backend, "fp16", False) else torch.float32
    imgs = imgs_bchw_u8.to(device, non_blocking=True).to(dtype).div_(255.0)
    if getattr(backend, "channels_last", False):
        imgs = imgs.to(memory_format=torch.channels_last)
    raw = backend(imgs)
    preds = nms.non_max_suppression(
        raw,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        classes=classes,
        agnostic=False,
        max_det=max_det,
        nc=0,
        end2end=getattr(backend, "end2end", False),
    )
    in_hw = imgs.shape[2:]
    results = []
    for pred, (oh, ow) in zip(preds, orig_shapes_hw.tolist()):
        if len(pred):
            boxes = pred[:, :4].clone().float()
            ops.scale_boxes(in_hw, boxes, (int(oh), int(ow)))
            results.append({
                "boxes": boxes.cpu().numpy().astype(np.float32),
                "scores": pred[:, 4].float().cpu().numpy().astype(np.float32),
            })
        else:
            results.append({
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
            })
    return results


def _forward_sm_backbone_spatial(model, imgs_5d: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
    """Run SoccerMaster spatial backbone (layers 0..temporal_start_layer-1), compatible with
    both ``spatial_only=True`` forks and unmodified upstream SoccerMaster checkouts.
    """
    sig = inspect.signature(model.backbone.forward)
    if "spatial_only" in sig.parameters:
        return model.backbone(imgs_5d, text=None, spatial_only=True)

    vm = getattr(model.backbone, "vision_model", None)
    if (
        vm is not None
        and hasattr(vm, "vision_model_embedding")
        and hasattr(vm, "encoder_blocks")
        and hasattr(vm, "temporal_start_layer")
    ):
        B, T, C, H, W = imgs_5d.shape
        x = vm.vision_model_embedding(imgs_5d.reshape(B * T, C, H, W))
        for idx in range(vm.temporal_start_layer):
            x = vm.encoder_blocks[idx](x, B, T)
        local_features = x.reshape(B, T, x.shape[1], x.shape[2])
        return {"global_features": None, "local_features": local_features, "text_features": None}

    return model.backbone(imgs_5d, text=None)


@torch.no_grad()
def infer_soccermaster_spatial_batch(
    model,
    sm_imgs_bchw: torch.Tensor,
    orig_shapes_hw: torch.Tensor,
    device: str,
    use_bf16: bool = True,
    kp_conf_th: float = 0.10,
    line_conf_th: float = 0.10,
    det_score_th: float = 0.25,
) -> List[Dict]:
    """Run SoccerMaster spatial backbone ONCE + loaded spatial heads:
    - ``KeypointsDetection`` -> 57 keypoints (when loaded)
    - ``LinesDetection`` -> 23 lines, 2 endpoints each (when loaded)
    - ``SoccerNetGSR_Detection`` -> boxes/scores + role + jersey_number attributes
    """
    B = sm_imgs_bchw.shape[0]
    imgs_5d = sm_imgs_bchw.to(device, non_blocking=True).unsqueeze(1)  # [B, 1, 3, 512, 512]
    has_kp = "KeypointsDetection" in model.multi_task_head
    has_ln = "LinesDetection" in model.multi_task_head

    use_autocast = bool(use_bf16 and torch.device(device).type == "cuda")
    if use_autocast:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bb_out = _forward_sm_backbone_spatial(model, imgs_5d)
            kp_out = model.multi_task_head["KeypointsDetection"](bb_out, None) if has_kp else None
            ln_out = model.multi_task_head["LinesDetection"](bb_out, None) if has_ln else None
        # Cast local_features to fp32 for MSDeformAttn CUDA kernel (requires fp32)
        bb_out_fp32 = {
            "global_features": bb_out["global_features"].float() if bb_out.get("global_features") is not None else None,
            "local_features": bb_out["local_features"].float(),
        }
        det_out = model.multi_task_head["SoccerNetGSR_Detection"](bb_out_fp32, None)
    else:
        bb_out = _forward_sm_backbone_spatial(model, imgs_5d)
        kp_out = model.multi_task_head["KeypointsDetection"](bb_out, None) if has_kp else None
        ln_out = model.multi_task_head["LinesDetection"](bb_out, None) if has_ln else None
        det_out = model.multi_task_head["SoccerNetGSR_Detection"](bb_out, None)

    # 1. Decode 57 keypoints on GPU (bitwise-identical separable 1D max_pool2d)
    if kp_out is not None:
        kp_hm = kp_out["pred_keypoints_heatmap"][:, 0, :-1, :, :].float()  # [B, 57, 256, 256]
        pad_k = 15
        kp_padded = F.pad(kp_hm, (pad_k, pad_k, pad_k, pad_k), mode="constant", value=1.0)
        kp_max = F.max_pool2d(
            F.max_pool2d(kp_padded, kernel_size=(1, 2 * pad_k + 1), stride=1, padding=0),
            kernel_size=(2 * pad_k + 1, 1),
            stride=1,
            padding=0,
        )
        kp_hm = kp_hm * (kp_max == kp_hm)
        kp_scores, kp_idx = kp_hm.view(B, 57, -1).max(dim=-1)  # [B, 57]
        kp_v = (kp_idx // 256).float() * 2.0
        kp_u = (kp_idx % 256).float() * 2.0
        kp_scores_np = kp_scores.cpu().numpy()
        kp_u_np = kp_u.cpu().numpy()
        kp_v_np = kp_v.cpu().numpy()
    else:
        kp_scores_np = kp_u_np = kp_v_np = None

    # 2. Decode 23 lines (2 endpoints each) on GPU (bitwise-identical separable 1D max_pool2d)
    if ln_out is not None:
        ln_hm = ln_out["pred_lines_heatmap"][:, 0, :-1, :, :].float()  # [B, 23, 256, 256]
        pad_l = 10
        ln_max = F.max_pool2d(
            F.max_pool2d(ln_hm, kernel_size=(1, 2 * pad_l + 1), stride=1, padding=(0, pad_l)),
            kernel_size=(2 * pad_l + 1, 1),
            stride=1,
            padding=(pad_l, 0),
        )
        ln_hm = ln_hm * (ln_max == ln_hm)
        ln_scores, ln_idx = torch.topk(ln_hm.view(B, 23, -1), k=2, dim=-1, sorted=True)  # [B, 23, 2]
        ln_v = (ln_idx // 256).float() * 2.0
        ln_u = (ln_idx % 256).float() * 2.0
        ln_scores_np = ln_scores.cpu().numpy()
        ln_u_np = ln_u.cpu().numpy()
        ln_v_np = ln_v.cpu().numpy()
    else:
        ln_scores_np = ln_u_np = ln_v_np = None

    # 3. Decode SoccerNetGSR_Detection + role + jersey_number (top-100 queries, filtered by det_score_th)
    logits = det_out["pred_logits"][:, 0]  # [B, 300, 1]
    boxes_cxcywh = det_out["pred_boxes"][:, 0]  # [B, 300, 4]
    probs = logits.sigmoid().squeeze(-1)  # [B, 300]
    topk_scores, topk_q = torch.topk(probs, k=100, dim=1)

    cx, cy, bw, bh = boxes_cxcywh.unbind(-1)
    boxes_xyxy_norm = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)
    topk_boxes_norm = torch.gather(boxes_xyxy_norm, 1, topk_q.unsqueeze(-1).expand(-1, -1, 4))

    role_probs_all = F.softmax(det_out["pred_roles"][:, 0], dim=-1)  # [B, 300, 6]
    role_max_p, role_ids = role_probs_all.max(dim=-1)
    topk_role_ids = torch.gather(role_ids, 1, topk_q)
    topk_role_probs = torch.gather(role_max_p, 1, topk_q)

    jn_probs_all = F.softmax(det_out["pred_jn_holistic"][:, 0], dim=-1)  # [B, 300, 101]
    jn_max_p, jn_ids = jn_probs_all.max(dim=-1)
    topk_jn_ids = torch.gather(jn_ids, 1, topk_q)
    topk_jn_probs = torch.gather(jn_max_p, 1, topk_q)

    dh_ids = det_out["pred_digit_head"][:, 0].argmax(dim=-1)
    dt_ids = det_out["pred_digit_tail"][:, 0].argmax(dim=-1)
    topk_dh = torch.gather(dh_ids, 1, topk_q)
    topk_dt = torch.gather(dt_ids, 1, topk_q)

    topk_scores_np = topk_scores.cpu().numpy()
    topk_boxes_np = topk_boxes_norm.cpu().numpy()
    topk_role_ids_np = topk_role_ids.cpu().numpy()
    topk_role_probs_np = topk_role_probs.cpu().numpy()
    topk_jn_ids_np = topk_jn_ids.cpu().numpy()
    topk_jn_probs_np = topk_jn_probs.cpu().numpy()
    topk_dh_np = topk_dh.cpu().numpy()
    topk_dt_np = topk_dt.cpu().numpy()

    hw_list = orig_shapes_hw.tolist()
    outputs: List[Dict] = []
    for b in range(B):
        oh, ow = float(hw_list[b][0]), float(hw_list[b][1])
        sx, sy = ow / 512.0, oh / 512.0

        kps = []
        if kp_scores_np is not None:
            for k_id in range(57):
                sc = float(kp_scores_np[b, k_id])
                if sc >= kp_conf_th:
                    kps.append([k_id, round(float(kp_u_np[b, k_id] * sx), 1), round(float(kp_v_np[b, k_id] * sy), 1), round(sc, 4)])

        lns = []
        if ln_scores_np is not None:
            for l_id in range(23):
                s1 = float(ln_scores_np[b, l_id, 0])
                s2 = float(ln_scores_np[b, l_id, 1])
                if s1 >= line_conf_th and s2 >= line_conf_th:
                    lns.append([
                        l_id,
                        round(float(ln_u_np[b, l_id, 0] * sx), 1),
                        round(float(ln_v_np[b, l_id, 0] * sy), 1),
                        round(s1, 4),
                        round(float(ln_u_np[b, l_id, 1] * sx), 1),
                        round(float(ln_v_np[b, l_id, 1] * sy), 1),
                        round(s2, 4),
                    ])

        m = topk_scores_np[b] >= det_score_th
        bx = topk_boxes_np[b, m].copy()
        if len(bx):
            bx[:, [0, 2]] *= ow
            bx[:, [1, 3]] *= oh
            bx[:, [0, 2]] = np.clip(bx[:, [0, 2]], 0.0, ow)
            bx[:, [1, 3]] = np.clip(bx[:, [1, 3]], 0.0, oh)

        outputs.append({
            "keypoints": kps,
            "lines": lns,
            "det_boxes": bx.astype(np.float32),
            "det_scores": topk_scores_np[b, m].astype(np.float32),
            "det_role_ids": topk_role_ids_np[b, m].astype(np.int16),
            "det_role_probs": topk_role_probs_np[b, m].astype(np.float32),
            "det_jn_ids": topk_jn_ids_np[b, m].astype(np.int16),
            "det_jn_probs": topk_jn_probs_np[b, m].astype(np.float32),
            "det_dh_ids": topk_dh_np[b, m].astype(np.int16),
            "det_dt_ids": topk_dt_np[b, m].astype(np.int16),
        })
    return outputs


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    a1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    a2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    ix1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    iy1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    ix2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    iy2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    return inter / (a1[:, None] + a2[None, :] - inter + 1e-8)


def decode_jersey_fields(jn_id: int, jn_prob: float, dh_id: int, dt_id: int) -> Tuple[Optional[int], float, Optional[int], Optional[int]]:
    jn = int(jn_id) if 0 <= int(jn_id) < 100 else None
    dh = int(dh_id) + 1 if 0 <= int(dh_id) <= 8 else None
    dt = int(dt_id) if 0 <= int(dt_id) <= 9 else None
    return jn, round(float(jn_prob), 4), dh, dt


def align_sm_attributes_to_boxes(
    target_boxes: np.ndarray,
    box_sources: Sequence[str],
    sm_pred: Dict,
    iou_th: float = 0.30,
) -> List[Dict]:
    """Attach SoccerMaster role & jersey_number attributes (NO SoccerMaster boxes)
    to authoritative person boxes via greedy 1-to-1 IoU matching.
    """
    sm_boxes = sm_pred["det_boxes"]
    if len(target_boxes) == 0 or len(sm_boxes) == 0:
        return []
    ious = box_iou_matrix(target_boxes, sm_boxes)
    ti_arr, si_arr = np.where(ious >= iou_th)
    if len(ti_arr) == 0:
        return []
    pair_ious = ious[ti_arr, si_arr]
    order = np.argsort(-pair_ious)
    used_t = set()
    used_s = set()
    aligned = []
    for idx in order:
        ti = int(ti_arr[idx])
        si = int(si_arr[idx])
        if ti in used_t or si in used_s:
            continue
        used_t.add(ti)
        used_s.add(si)
        jn, jn_p, dh, dt = decode_jersey_fields(
            sm_pred["det_jn_ids"][si],
            sm_pred["det_jn_probs"][si],
            sm_pred["det_dh_ids"][si],
            sm_pred["det_dt_ids"][si],
        )
        aligned.append({
            "box_idx": ti,
            "source": box_sources[ti],
            "match_iou": round(float(pair_ious[idx]), 4),
            "sm_score": round(float(sm_pred["det_scores"][si]), 4),
            "role": ID2ROLE.get(int(sm_pred["det_role_ids"][si])),
            "role_prob": round(float(sm_pred["det_role_probs"][si]), 4),
            "jersey_number": jn,
            "jersey_prob": jn_p,
            "digit_head": dh,
            "digit_tail": dt,
        })
    aligned.sort(key=lambda x: x["box_idx"])
    return aligned


def project_foot_via_camera(u: float, v: float, K: np.ndarray, R: np.ndarray, C: np.ndarray) -> Optional[Tuple[float, float]]:
    """Ray-plane intersection with z=0 pitch plane in centered pitch world coordinates ([-52.5, 52.5] x [-34, 34])."""
    try:
        ray_cam = np.linalg.solve(K, np.array([u, v, 1.0], dtype=np.float64))
        ray_w = R.T @ ray_cam
        if abs(ray_w[2]) < 1e-6:
            return None
        s = -C[2] / ray_w[2]
        if s <= 0.0:
            return None
        pw = C + s * ray_w
        if not np.isfinite(pw).all() or abs(pw[0]) > 200.0 or abs(pw[1]) > 200.0:
            return None
        return float(pw[0]), float(pw[1])
    except Exception:
        return None


def fit_homography_from_sm_keypoints(
    keypoints: List[List[float]],
    width: float,
    height: float,
    min_kp_score: float = 0.25,
) -> Optional[np.ndarray]:
    """Estimate image_px -> centered pitch ([-52.5, 52.5] x [-34, 34]) homography H from SoccerMaster ground keypoints."""
    del width, height
    img_pts = []
    wld_pts = []
    for kp_id, x_px, y_px, sc in keypoints:
        if kp_id in GOAL_CROSSBAR_KP_IDS or sc < min_kp_score:
            continue
        img_pts.append([x_px, y_px])
        wld_pts.append(KP_WORLD_57_CENTERED[kp_id])
    if len(img_pts) < 4:
        return None
    src = np.asarray(img_pts, dtype=np.float64)
    dst = np.asarray(wld_pts, dtype=np.float64)
    if (dst[:, 0].max() - dst[:, 0].min()) < 3.0 or (dst[:, 1].max() - dst[:, 1].min()) < 3.0:
        return None
    H, mask = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if H is None or mask is None or int(mask.sum()) < 4:
        return None
    if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        return None
    inl = mask.ravel().astype(bool)
    src_h = np.concatenate([src[inl], np.ones((int(inl.sum()), 1))], axis=1)
    proj = (H @ src_h.T).T
    if np.any(np.abs(proj[:, 2]) < 1e-6):
        return None
    proj_xy = proj[:, :2] / proj[:, 2:3]
    err_m = np.linalg.norm(proj_xy - dst[inl], axis=1)
    if float(np.median(err_m)) > 2.5:
        return None
    return H


def project_foot_via_homography(u: float, v: float, H: np.ndarray) -> Optional[Tuple[float, float]]:
    p = H @ np.array([u, v, 1.0], dtype=np.float64)
    if abs(p[2]) < 1e-6:
        return None
    x, y = float(p[0] / p[2]), float(p[1] / p[2])
    if not (np.isfinite(x) and np.isfinite(y)) or abs(x) > 200.0 or abs(y) > 200.0:
        return None
    return x, y


def gate_self_referees_scheme_a(
    existing_players_xyxy: np.ndarray,
    yolo_boxes: np.ndarray,
    yolo_scores: np.ndarray,
    sm_pred: Dict,
    width: int,
    height: int,
    self_camera: Optional[Dict] = None,
    yolo_conf_th: float = 0.15,
    sm_conf_th: float = 0.50,
    existing_overlap_iou: float = 0.30,
    sm_match_iou: float = 0.30,
    pitch_x_limit: float = 55.5,
    pitch_y_limit: float = 36.5,
) -> List[Dict]:
    """Scheme A: Extract missing referees on data/self using tight YOLO11x@1280 boxes gated by:
    1. Non-overlapping with existing data/self player boxes (IoU < 0.30)
    2. Confirmed by SoccerMaster SoccerNetGSR_Detection (score >= 0.50, role not in {'other', 'ball'})
    3. Pitch-boundary gate (|X| <= 55.5m, |Y| <= 36.5m) via data/self valid camera OR SoccerMaster keypoints homography;
       fallback without valid geometry requires sm_role == 'referee' & sm_score >= 0.60 & yolo_score >= 0.35.
    """
    if len(yolo_boxes) == 0 or len(sm_pred["det_boxes"]) == 0:
        return []

    ymask = yolo_scores >= yolo_conf_th
    yb = yolo_boxes[ymask]
    ys = yolo_scores[ymask]
    if len(yb) == 0:
        return []

    sm_b = sm_pred["det_boxes"]
    sm_s = sm_pred["det_scores"]
    sm_r = sm_pred["det_role_ids"]
    sm_rp = sm_pred["det_role_probs"]
    sm_valid = (sm_s >= sm_conf_th) & (sm_r != 2) & (sm_r != 0)
    if not sm_valid.any():
        return []
    sm_b = sm_b[sm_valid]
    sm_s = sm_s[sm_valid]
    sm_r = sm_r[sm_valid]
    sm_rp = sm_rp[sm_valid]

    if len(existing_players_xyxy) > 0:
        ious_ex = box_iou_matrix(yb, existing_players_xyxy)
        not_existing = ious_ex.max(axis=1) < existing_overlap_iou
        yb = yb[not_existing]
        ys = ys[not_existing]
    if len(yb) == 0:
        return []

    if len(existing_players_xyxy) > 0:
        ious_sm_ex = box_iou_matrix(sm_b, existing_players_xyxy)
        sm_not_ex = ious_sm_ex.max(axis=1) < existing_overlap_iou
        sm_b = sm_b[sm_not_ex]
        sm_s = sm_s[sm_not_ex]
        sm_r = sm_r[sm_not_ex]
        sm_rp = sm_rp[sm_not_ex]
    if len(sm_b) == 0:
        return []

    K = R = C = None
    H_kp = None
    if self_camera is not None:
        K = np.asarray(self_camera["K"], dtype=np.float64)
        R = np.asarray(self_camera["R"], dtype=np.float64)
        C = np.asarray(self_camera["C"], dtype=np.float64).reshape(3)
    else:
        H_kp = fit_homography_from_sm_keypoints(sm_pred["keypoints"], float(width), float(height))

    ious_ys = box_iou_matrix(yb, sm_b)
    yi_arr, si_arr = np.where(ious_ys >= sm_match_iou)
    if len(yi_arr) == 0:
        return []
    pair_ious = ious_ys[yi_arr, si_arr]
    order = np.argsort(-pair_ious)
    used_y = set()
    used_s = set()

    added: List[Dict] = []
    for idx in order:
        yi = int(yi_arr[idx])
        si = int(si_arr[idx])
        if yi in used_y or si in used_s:
            continue
        used_y.add(yi)
        used_s.add(si)

        x1, y1, x2, y2 = [float(v) for v in yb[yi]]
        ysc = float(ys[yi])
        ssc = float(sm_s[si])
        role_name = ID2ROLE.get(int(sm_r[si]), "referee")
        rprob = float(sm_rp[si])

        fu, fv = 0.5 * (x1 + x2), y2
        pitch_xy = None
        gate_src = "sm_role_fallback"
        if K is not None:
            pitch_xy = project_foot_via_camera(fu, fv, K, R, C)
            if pitch_xy is not None:
                gate_src = "self_camera"
        if pitch_xy is None and H_kp is not None:
            pitch_xy = project_foot_via_homography(fu, fv, H_kp)
            if pitch_xy is not None:
                gate_src = "sm_homography"

        if pitch_xy is not None:
            px, py = pitch_xy
            if abs(px) > pitch_x_limit or abs(py) > pitch_y_limit:
                continue
        else:
            if role_name != "referee" or ssc < 0.60 or ysc < 0.35:
                continue

        added.append({
            "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "yolo_score": round(ysc, 4),
            "sm_score": round(ssc, 4),
            "sm_role": role_name,
            "sm_role_prob": round(rprob, 4),
            "match_iou": round(float(pair_ious[idx]), 4),
            "pitch_xy_m": [round(pitch_xy[0], 2), round(pitch_xy[1], 2)] if pitch_xy is not None else None,
            "gate_source": gate_src,
        })

    added.sort(key=lambda d: -d["yolo_score"])
    return added
