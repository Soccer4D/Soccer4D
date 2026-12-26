"""Unified multi-GPU pseudo-label generation and inspection pipeline.

Reproduces the derived inputs consumed by ``soccer_recon.perception.data.prepare_index``:
  1. Projected WorldPose 2D person boxes (``outputs/player_detection_eval/worldpose_gt_boxes_all.json``)
  2. Verified ISSIA camera video-to-XGTF alignment (``outputs/player_detection_eval/issia_alignment.json``)
  3. Harmonized multi-dataset pseudo-labels (SoccerMaster spatial keypoints/lines/roles/jersey
     numbers + SoccerNet-v3D ball detections + optional YOLO11x Scheme-A referee gating)
     under ``outputs/pseudo_labels/``
  4. Optional visual inspection pack under ``outputs/pseudo_labels_viz/``

CLI entrypoints:
  - ``python -m soccer_recon.perception.pseudo_label_pipeline.precompute_worldpose_gt``
  - ``python -m soccer_recon.perception.pseudo_label_pipeline.verify_issia_alignment``
  - ``python -m soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels --mode ...``
  - ``python -m soccer_recon.perception.pseudo_label_pipeline.build_viz_webapp``
"""
from __future__ import annotations

__all__ = [
    "common",
    "precompute_worldpose_gt",
    "verify_issia_alignment",
    "run_pseudo_labels",
    "build_viz_webapp",
]
