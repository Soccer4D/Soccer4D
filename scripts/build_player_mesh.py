#!/usr/bin/env python3
"""Build the basic clothed WebGL player from a locally licensed neutral SMPL-X file."""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soccer_recon.appearance.portrait_shader import EYE_END, EYE_START


def _skin(weights, parents):
    """Fold fingers, jaw and eyes into their nearest animated ancestor."""
    weights = weights.astype(np.float64, copy=True)
    for j in range(weights.shape[1] - 1, 21, -1):
        if not 0 <= parents[j] < j:
            raise ValueError("Invalid SMPL-X joint hierarchy")
        weights[:, parents[j]] += weights[:, j]
    ids = np.argsort(-weights[:, :22], axis=1, kind="stable")[:, :4]
    top = np.take_along_axis(weights, ids, axis=1)
    mass = top.sum(axis=1, keepdims=True)
    if np.any(mass <= 0):
        raise ValueError("Missing skin weights")
    # Quantize cumulative weights so each vertex sums to exactly 255.
    cumulative = np.rint(np.cumsum(top * (255.0 / mass), axis=1))
    return ids.astype("u1"), np.diff(cumulative, axis=1, prepend=0).astype("u1")


def _normals(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for col in faces.T:
        np.add.at(normals, col, area)
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths < 1e-14):
        raise ValueError("Isolated or degenerate mesh vertex")
    return normals / lengths[:, None]


# Chart numbers are local to this generator. The material IDs are shared with WebGL.
HAIR, SKIN, FRONT, BACK, LEFT, RIGHT, SHORTS, SOCKS, BOOTS, HANDS = range(10)
MATERIAL = np.array([0, 1, 2, 2, 2, 2, 3, 4, 5, 6], dtype="u1")


def _charts(centers):
    """Split the neutral T-pose into panels, using pelvis-relative metres."""
    x, y, z = centers.T
    side = np.abs(x)
    hairline = 0.655 + 0.063 * np.tanh((z + 0.035) / 0.047)
    shirt = (y >= -0.005) & (y < 0.47 + 0.035 * np.minimum(side / 0.11, 1))
    return np.select(
        [y < -0.862, y < -0.535, y < -0.255, y < -0.005,
         side > 0.665, side > 0.338, (side > 0.205) & (y > 0.24),
         y > hairline, shirt],
        [BOOTS, SOCKS, SKIN, SHORTS, HANDS, SKIN, np.where(x > 0, LEFT, RIGHT),
         HAIR, np.where(z > -0.025, FRONT, BACK)],
        default=SKIN,
    )


def _kit_uv(p, charts):
    """Pixel coordinates match the top-left origin of the 1024px kit canvas."""
    x, y, z = p.T
    uv = np.zeros((len(p), 2))

    def panel(chart, u, v, x0, y0, x1, y1):
        mask = charts == chart
        uv[mask, 0] = x0 + (x1 - x0) * np.clip(u[mask], 0, 1)
        uv[mask, 1] = y0 + (y1 - y0) * np.clip(v[mask], 0, 1)

    panel(FRONT, 0.5 + x / 0.40, (0.51 - y) / 0.53, 23, 27, 245, 485)
    panel(BACK, 0.5 - x / 0.40, (0.51 - y) / 0.53, 267, 27, 491, 485)
    for chart, origin in ((LEFT, 540), (RIGHT, 784)):
        panel(chart, (np.abs(x) - 0.20) / 0.14, (0.49 - y) / 0.19,
              origin, 29, origin + 212, 239)
    panel(SHORTS, 0.5 + x / 0.42, -y / 0.26, 541, 273, 997, 485)
    panel(SOCKS, 0.5 + x / 0.38, (-y - 0.535) / 0.33, 29, 541, 487, 749)
    panel(BOOTS, (z + 0.14) / 0.28, (-y - 0.86) / 0.10, 550, 546, 988, 744)
    panel(HAIR, 0.5 + x / 0.19, (z + 0.14) / 0.24, 555, 807, 736, 955)
    panel(SKIN, 0.5 + x / 0.20, (0.76 - y) / 0.24, 52, 816, 463, 977)
    panel(HANDS, (np.abs(x) - 0.66) / 0.20, (0.44 - y) / 0.15, 825, 813, 967, 882)
    return uv / 1024


def _build(vertices, faces, weights, parents):
    """Keep shared positions at garment seams, splitting only the texture coordinates."""
    charts = _charts(vertices[faces].mean(axis=1))
    # Match the portrait shaders' head scale and feather the change into the neck.
    neck = np.array([0.0, 0.562, -0.018])
    blend_head = np.clip((vertices[:, 1:2] - 0.49) / 0.08, 0, 1)
    vertices = vertices - 0.045 * blend_head * (vertices - neck)
    # Average the cloth thickness at seams to keep the silhouette watertight.
    thickness = np.array([0.013, 0, 0.010, 0.015, 0.003, 0.008, 0])[MATERIAL[charts]]
    pad = np.bincount(faces.ravel(), weights=np.repeat(thickness, 3))
    pad /= np.maximum(np.bincount(faces.ravel()), 1)
    clothed = vertices + _normals(vertices, faces) * pad[:, None]
    normals = _normals(clothed, faces)
    joints, blend = _skin(weights, parents)

    # The optional portrait renderer reserves a contiguous block for both eye globes.
    eyes = np.isin(weights.argmax(axis=1), [23, 24])
    keys = charts[:, None] * len(vertices) + faces
    unique, inverse = np.unique(keys, return_inverse=True)
    chart, source = np.divmod(unique, len(vertices))
    globe = np.flatnonzero(eyes[source])
    body = np.flatnonzero(~eyes[source])
    if len(globe) != EYE_END - EYE_START or len(body) < EYE_START:
        raise ValueError("Expected the standard SMPL-X neutral eye topology")
    order = np.concatenate([body[:EYE_START], globe, body[EYE_START:]])
    source, chart = source[order], chart[order]
    if len(source) > 65535:
        raise ValueError("PBRM requires 16-bit vertex indices")
    triangles = np.argsort(order)[inverse.reshape(-1, 3)]
    material = np.zeros((len(source), 4), dtype="u1")
    material[:, 0] = MATERIAL[chart]
    material[:, 1] = 255  # No baked occlusion.
    header = struct.pack("<4sIII", b"PBRM", len(source), len(faces), 1)
    return b"".join([
        header, clothed[source].astype("<f4").tobytes(), normals[source].astype("<f4").tobytes(),
        _kit_uv(clothed[source], chart).astype("<f4").tobytes(),
        joints[source].tobytes(), blend[source].tobytes(), material.tobytes(),
        triangles.astype("<u2").tobytes(),
    ])


def build_mesh(model: Path) -> bytes:
    """Read the neutral model locally. Ignore optional pickled metadata."""
    with np.load(model, allow_pickle=False) as data:
        vertices = data["v_template"].astype(np.float64)
        faces = data["f"]
        weights = data["weights"]
        regressor = data["J_regressor"]
        parents = data["kintree_table"][0].astype(np.int64)
    if (vertices.shape != (10475, 3) or faces.shape != (20908, 3)
            or weights.shape != (10475, 55) or regressor.shape != (55, 10475)
            or parents.shape != (55,) or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Expected the standard 55-joint SMPLX_NEUTRAL.npz")
    if not all(np.isfinite(a).all() for a in (vertices, weights, regressor)) or weights.min() < 0:
        raise ValueError("Invalid vertices, joint regressor or skin weights")
    vertices -= regressor[0] @ vertices
    return _build(vertices, faces.astype(np.int64), weights, parents)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "assets/smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/appearance/smplx_pbr_mesh.bin")
    parser.add_argument("--force", action="store_true", help="Replace an existing local mesh.")
    args = parser.parse_args(argv)
    if args.output.resolve() == args.model.resolve():
        parser.error("Choose a different path for the output mesh.")
    if args.output.is_symlink():
        parser.error(f"Refusing to write through a symbolic link at {args.output}. Choose a new --output path.")
    if args.output.exists() and not args.force:
        parser.error(f"{args.output} already exists. Use --force to replace it.")
    try:
        mesh = build_mesh(args.model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("wb" if args.force else "xb") as output:
            output.write(mesh)
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.error(str(error))
    print(f"Wrote {args.output} ({len(mesh):,} bytes)")


if __name__ == "__main__":
    main()
