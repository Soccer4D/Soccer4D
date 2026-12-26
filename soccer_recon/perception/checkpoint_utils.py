"""Helpers for stripping frozen SMPL-X buffers from SoccerYolo checkpoints and validating loads."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

SMPL_LAYER_KEY_PREFIX = "mesh_head.smpl_layer."


def strip_smpl_layer_keys(sd: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of state_dict without frozen SMPL-X body-model buffers."""
    return {k: v for k, v in sd.items() if not k.startswith(SMPL_LAYER_KEY_PREFIX)}


def prepare_soccer_yolo_state_dict(
    sd: Mapping[str, Any],
    *,
    enable_mesh: bool = True,
    enable_ball_height: bool = True,
) -> Dict[str, Any]:
    """Filter a SoccerYolo state_dict so frozen SMPL-X buffers always load from local SMPL-X files."""
    out: Dict[str, Any] = {}
    for k, v in sd.items():
        if k.startswith(SMPL_LAYER_KEY_PREFIX):
            continue
        if not enable_mesh and k.startswith("mesh_head."):
            continue
        if not enable_ball_height and k.startswith("ball_height_head."):
            continue
        out[k] = v
    return out


def validate_soccer_yolo_load_result(
    missing: Iterable[str],
    unexpected: Iterable[str],
    *,
    allow_missing_ball_height: bool = False,
) -> None:
    """Enforce strict loading on all learned weights while allowing frozen SMPL-X buffers to stay local."""
    allowed_missing = (SMPL_LAYER_KEY_PREFIX,) + (("ball_height_head.",) if allow_missing_ball_height else ())
    bad_missing = [k for k in missing if not k.startswith(allowed_missing)]
    bad_unexpected = list(unexpected)
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"SoccerYolo checkpoint load mismatch: missing={bad_missing}, unexpected={bad_unexpected}"
        )


def _scrub_path_str(val: Any) -> Any:
    if isinstance(val, str) and ("/" in val or "\\" in val):
        return Path(val.replace("\\", "/")).name
    return val


def sanitize_unified_payload(payload: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Strip frozen SMPL-X tensors and local filesystem paths from a unified checkpoint dict."""
    clean = dict(payload)
    removed: List[str] = []

    for sd_key in ("ema", "model"):
        sd = clean.get(sd_key)
        if isinstance(sd, Mapping):
            dropped = sorted(k for k in sd if isinstance(k, str) and k.startswith(SMPL_LAYER_KEY_PREFIX))
            if dropped:
                removed.extend(f"{sd_key}.{k}" for k in dropped)
                clean[sd_key] = strip_smpl_layer_keys(sd)

    if "base_checkpoint" in clean:
        clean["base_checkpoint"] = _scrub_path_str(clean["base_checkpoint"])

    ens = clean.get("ball_height_ensemble")
    if isinstance(ens, list):
        clean_ens = []
        for item in ens:
            if isinstance(item, Mapping):
                item_copy = dict(item)
                if "source_checkpoint" in item_copy:
                    item_copy["source_checkpoint"] = _scrub_path_str(item_copy["source_checkpoint"])
                clean_ens.append(item_copy)
            else:
                clean_ens.append(item)
        clean["ball_height_ensemble"] = clean_ens

    return clean, removed
