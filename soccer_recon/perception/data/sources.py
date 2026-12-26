"""Paths and dataset loaders for the optional training and pseudo-label pipelines."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def dataset_dir(root: Path, marker: str, nested: str) -> Path:
    """Prefer direct dataset mounts, with support for the older nested exports."""
    if (root / marker).exists():
        return root
    fallback = Path(os.path.normpath(root / nested))
    if (fallback / marker).exists():
        return fallback
    return root


def _prefer_existing(primary: Path, fallback: Path) -> Path:
    if not primary.is_file() and fallback.is_file():
        return fallback
    return primary


DEFAULT_ISSIA_ROOT = dataset_dir(
    DATA / "issia_soccer", "original/annotations", "data/issia-soccer"
)
DEFAULT_SOCCERNET_V3_ROOT = dataset_dir(
    DATA / "soccernet_v3", "england_epl", "data/soccernet-v3"
)
DEFAULT_WORLDPOSE_ROOT = dataset_dir(
    DATA / "worldpose/data/worldpose_full_20261013", "split_assignment.json",
    "../football_match/data/worldpose_full_20261013",
)
if os.environ.get("SOCCER4D_WORLDPOSE_ROOT"):
    DEFAULT_WORLDPOSE_ROOT = Path(os.environ["SOCCER4D_WORLDPOSE_ROOT"]).expanduser().resolve()

DEFAULT_INDEX_DIR = ROOT / "outputs/data_index"
DEFAULT_PSEUDO_ROOT = ROOT / "outputs/pseudo_labels"
DEFAULT_SELF_SEG_ROOT = DATA / "self/segments"
DEFAULT_WP_GT_ALL_JSON = _prefer_existing(
    ROOT / "outputs/player_detection_eval/worldpose_gt_boxes_all.json",
    ROOT / "third_party/SoccerMaster/codes/SoccerMaster/outputs/player_detection_eval/worldpose_gt_boxes_all.json",
)
DEFAULT_ISSIA_ALIGN_JSON = _prefer_existing(
    ROOT / "outputs/player_detection_eval/issia_alignment.json",
    ROOT / "third_party/SoccerMaster/codes/SoccerMaster/outputs/player_detection_eval/issia_alignment.json",
)

# Official SoccerNet-v3 player + goalkeeper + referee classes (merged into single 'person' class)
SOCCERNET_V3_PLAYER_REF_CLASSES = frozenset({
    "Player team left",
    "Player team right",
    "Goalkeeper team left",
    "Goalkeeper team right",
    "Main referee",
    "Side referee",
})
SOCCERNET_V3_STAFF_CLASSES = frozenset({"Staff members"})


def preprocess_soccermaster_image(
    img_rgb,
    image_size: int = 512,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
):
    """Exact SoccerMaster evaluation preprocessing:
    ToTensor -> Bicubic resize (512, 512) without aspect ratio lock -> clamp(0, 1) -> Normalize(0.5, 0.5).
    """
    import torch
    from torchvision.transforms import v2

    t = v2.functional.to_image(img_rgb)
    t = v2.functional.to_dtype(t, torch.float32, scale=True)
    t = v2.functional.resize(t, [image_size, image_size], interpolation=v2.InterpolationMode.BICUBIC)
    t = torch.clamp(t, 0.0, 1.0)
    t = v2.functional.normalize(t, mean=list(mean), std=list(std))
    return t


def load_soccernet_v3_split(
    root: Path = DEFAULT_SOCCERNET_V3_ROOT,
    split: str = "test",
) -> List[Dict]:
    """Load an official SoccerNet-v3 split ('train', 'valid', or 'test') via SoccerNet.utils.getListGames."""
    try:
        from SoccerNet.utils import getListGames
    except ImportError as exc:
        raise ImportError(
            "The 'SoccerNet' package is required to enumerate SoccerNet-v3 splits. "
            "Install it with: pip install SoccerNet"
        ) from exc

    if split not in ("train", "valid", "test"):
        raise ValueError(f"Unsupported SoccerNet-v3 split: {split!r}")
    root = Path(root)
    games = getListGames(split, task="frames")
    samples: List[Dict] = []

    for game in games:
        label_path = root / game / "Labels-v3.json"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing SoccerNet-v3 label file: {label_path}")
        data = json.loads(label_path.read_text(encoding="utf-8"))
        for group in ("actions", "replays"):
            for fname, entry in data.get(group, {}).items():
                meta = entry["imageMetadata"]
                w = float(meta["width"])
                h = float(meta["height"])
                gt_boxes = []
                staff_boxes = []
                for b in entry.get("bboxes", []):
                    cls = b.get("class")
                    pts = b.get("points", {})
                    x1 = max(0.0, min(w, float(min(pts["x1"], pts["x2"]))))
                    y1 = max(0.0, min(h, float(min(pts["y1"], pts["y2"]))))
                    x2 = max(0.0, min(w, float(max(pts["x1"], pts["x2"]))))
                    y2 = max(0.0, min(h, float(max(pts["y1"], pts["y2"]))))
                    if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
                        continue
                    if cls in SOCCERNET_V3_PLAYER_REF_CLASSES:
                        gt_boxes.append([x1, y1, x2, y2])
                    elif cls in SOCCERNET_V3_STAFF_CLASSES:
                        staff_boxes.append([x1, y1, x2, y2])
                samples.append({
                    "sample_id": f"{game}/{fname}",
                    "image_path": str(root / game / fname),
                    "height": int(meta["height"]),
                    "width": int(meta["width"]),
                    "gt_boxes": gt_boxes,
                    "ignore_boxes": staff_boxes,
                    "group": group,
                    "game": game,
                })
    return samples


def get_issia_camera_paths(root: Path, cam_id: int) -> tuple[Path, Path]:
    prefix = f"Film Role-0 ID-{cam_id}"
    return (
        root / "original/videos" / f"{prefix} T-2 m00s00-000-m00s00-185.avi",
        root / "original/annotations" / f"{prefix} T-0 m00s00-026-m00s01-020.xgtf",
    )


def parse_issia_xgtf_persons(path: Path) -> tuple[int, dict[int, list[list[float]]]]:
    """Expand inclusive ViPER frame spans. Keep the source frame numbering."""
    tree = ElementTree.parse(path)
    count = tree.find(".//{*}file/{*}attribute[@name='NUMFRAMES']/{*}dvalue")
    boxes = defaultdict(list)
    for person in tree.iterfind(".//{*}object[@name='Person']"):
        for box in person.iterfind(".//{*}bbox"):
            attrs = box.attrib
            x, y, w, h = (float(attrs[k]) for k in ("x", "y", "width", "height"))
            if w < 1 or h < 1:
                continue
            for span in attrs.get("framespan", "").split():
                ends = span.split(":")
                for frame in range(int(ends[0]), int(ends[-1]) + 1):
                    boxes[frame].append([x, y, x + w, y + h])
    return int(count.get("value", "0")) if count is not None else 0, dict(boxes)


def clamp_boxes(boxes: list[list[float]], width: int, height: int) -> list[list[float]]:
    """Clip to image bounds, discarding boxes smaller than one pixel."""
    valid = []
    for x1, y1, x2, y2 in boxes:
        left, top = max(0.0, x1), max(0.0, y1)
        right, bottom = min(float(width), x2), min(float(height), y2)
        if right - left >= 1 and bottom - top >= 1:
            valid.append([left, top, right, bottom])
    return valid


def flip_boxes_horizontal(boxes: Sequence[Sequence[float]], width: int) -> List[List[float]]:
    w = float(width)
    return [[w - float(x2), float(y1), w - float(x1), float(y2)] for x1, y1, x2, y2 in boxes]

