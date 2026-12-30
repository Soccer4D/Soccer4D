"""General Stage-0 recovery for airborne soccer balls lost against cluttered backgrounds.

When a long pass or clearance flies across stadium stands, ad-boards, or bright sky,
single-frame detectors often drop out for 0.4–4.0 s while camera calibration and flanking
ascent/descent detections remain intact. This module bridges such same-shot gaps strictly
from calibrated cameras, ballistic aerodynamics, and homography-registered multi-frame
motion subtraction:

  1. Auto-detect long unobserved same-shot gaps with airborne ascent/descent kinematics
     (ignoring ground occlusions/dribbles and isolated 1–2 frame outlier blips).
  2. Fit an aerodynamic 3D ballistic arc (gravity + quadratic drag + Magnus curve) to the
     flanking detections to predict a tight 2D image search corridor.
  3. Warp adjacent exposures onto the predicted corridor via camera homography + LK affine
     registration, extract compact moving-blob candidates, and link them with velocity-guided
     Viterbi dynamic programming (bridging temporary top-of-frame exits without hallucinating).
  4. Refit the 3D ballistic arc, run subpixel `locate_ball` refinement, and apply strict
     reprojection, flanking-consistency, continuity, and SNR/mass acceptance gates before
     writing non-destructive `ball_recovered` observations.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from .ball3d_physics_wrapper import (
    BALL_RADIUS_M,
    parse_frame_ball_height,
    parse_frame_k1_list,
    ray_plane_intersect_z,
    smooth_cameras_shot_aware,
)
from .review_flight import locate_ball


def _raw_ball_2d(rec: Dict[str, Any]) -> Optional[np.ndarray]:
    """Read raw detector 2D center (ignoring any prior `ball_recovered`) for idempotence."""
    b = rec.get("ball")
    if isinstance(b, dict) and b.get("bbox_xyxy"):
        uv_sub = b.get("uv_subpixel")
        if isinstance(uv_sub, (list, tuple)) and len(uv_sub) == 2 and all(math.isfinite(float(v)) for v in uv_sub):
            return np.array([float(uv_sub[0]), float(uv_sub[1])], dtype=np.float64)
        x1, y1, x2, y2 = [float(v) for v in b["bbox_xyxy"]]
        return np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float64)
    best = None
    for o in rec.get("objects") or []:
        if o.get("cls") == "ball" and o.get("bbox_xyxy"):
            sc = float(o.get("conf", 0.0))
            if best is None or sc > best[0]:
                x1, y1, x2, y2 = [float(v) for v in o["bbox_xyxy"]]
                best = (sc, np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float64))
    return best[1] if best is not None else None


def _detect_camera_cuts(
    fids: Sequence[int], cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]
) -> set[int]:
    """Detect shot cuts from large camera rotation or center discontinuities."""
    cuts: set[int] = set()
    prev_i = None
    for i, cam in enumerate(cams):
        if cam is None:
            continue
        if prev_i is not None:
            _, R0, C0 = cams[prev_i]
            _, R1, C1 = cam
            tr = float(np.clip((np.trace(R0.T @ R1) - 1.0) * 0.5, -1.0, 1.0))
            ang_deg = math.degrees(math.acos(tr))
            step = max(1, i - prev_i)
            if ang_deg > max(8.0, 2.5 * step) or float(np.linalg.norm(C1 - C0)) > 4.0:
                cuts.add(int(fids[i]))
        prev_i = i
    return cuts


def _trim_flank_launch(run: Sequence[int], obs: Dict[int, np.ndarray], fps: float) -> List[int]:
    """Walk backward from the gap start to stop at the launch kick/contact kink."""
    if len(run) < 2:
        return list(run)
    k_ref = min(4, len(run))
    v_exit = (obs[run[-1]] - obs[run[-k_ref]]) / max(1.0, float(run[-1] - run[-k_ref]))
    v_exit_sp = float(np.linalg.norm(v_exit))
    max_back = int(round(1.5 * fps))
    start_idx = len(run) - 1
    for j in range(len(run) - 1, 0, -1):
        if run[-1] - run[j - 1] > max_back:
            break
        df = max(1.0, float(run[j] - run[j - 1]))
        v_step = (obs[run[j]] - obs[run[j - 1]]) / df
        if v_exit[1] < -2.5:
            # Stay inside the rising launch while vertical speed remains strongly upward.
            if v_step[1] > min(-1.5, 0.35 * v_exit[1]):
                break
        else:
            if float(np.linalg.norm(v_step - v_exit)) > max(6.0, 0.65 * v_exit_sp):
                break
        start_idx = j - 1
    return list(run[start_idx:])


def _trim_flank_landing(run: Sequence[int], obs: Dict[int, np.ndarray], fps: float) -> List[int]:
    """Walk forward from the gap end to stop at the landing bounce or reception kink."""
    if len(run) < 2:
        return list(run)
    max_fwd = int(round(1.8 * fps))
    end_idx = 0
    prev_v = None
    for j in range(len(run) - 1):
        if run[j + 1] - run[0] > max_fwd:
            break
        df = max(1.0, float(run[j + 1] - run[j]))
        v_step = (obs[run[j + 1]] - obs[run[j]]) / df
        if prev_v is not None:
            dv = float(np.linalg.norm(v_step - prev_v))
            if dv > max(5.5, 0.45 * float(np.linalg.norm(prev_v))):
                break
            if prev_v[1] > 2.5 and v_step[1] < 0.0:
                break
        end_idx = j + 1
        prev_v = v_step
    return list(run[: end_idx + 1])


def _find_airborne_gap_candidates(
    fids: Sequence[int],
    fid_to_i: Dict[int, int],
    cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    k1s: np.ndarray,
    obs: Dict[int, np.ndarray],
    obs_h: Dict[int, float],
    fps: float,
) -> Tuple[List[Dict[str, Any]], set[int]]:
    """Find same-shot missing-detection gaps with clear airborne ascent/descent flanks."""
    det_fids = sorted(obs)
    if len(det_fids) < 5:
        return [], set()

    runs: List[List[int]] = []
    for f in det_fids:
        if not runs or f - runs[-1][-1] > 3:
            runs.append([f])
        else:
            runs[-1].append(f)

    core_runs: List[List[int]] = []
    islands: set[int] = set()
    for idx, r in enumerate(runs):
        gap_l = (r[0] - runs[idx - 1][-1] - 1) if idx > 0 else 999
        gap_r = (runs[idx + 1][0] - r[-1] - 1) if idx + 1 < len(runs) else 999
        if len(r) <= 2 and gap_l >= 6 and gap_r >= 6:
            islands.update(r)
        else:
            core_runs.append(r)

    cuts = _detect_camera_cuts(fids, cams)
    min_gap = max(10, int(round(0.35 * fps)))
    max_gap = int(round(4.8 * fps))
    candidates: List[Dict[str, Any]] = []

    for run_a, run_b in zip(core_runs, core_runs[1:]):
        gap_l, gap_r = run_a[-1], run_b[0]
        gap = gap_r - gap_l - 1
        if gap < min_gap or gap > max_gap:
            continue
        if any(gap_l < c <= gap_r for c in cuts):
            continue
        pre = _trim_flank_launch(run_a, obs, fps)
        post = _trim_flank_landing(run_b, obs, fps)
        if len(pre) < 2 or len(post) < 2 or (len(pre) + len(post)) < 5:
            continue
        f0, f1 = pre[0], post[-1]
        if any(f not in fid_to_i for f in range(f0, f1 + 1)):
            continue
        span_cams = [cams[fid_to_i[f]] for f in range(f0, f1 + 1)]
        if sum(c is not None for c in span_cams) < 0.90 * len(span_cams):
            continue

        # Check airborne kinematic signature (rising on exit, descending on re-entry,
        # or long-distance flight >= 0.75 s and >= 8 m on pitch).
        v_pre = (obs[pre[-1]] - obs[pre[0]]) / max(1.0, float(pre[-1] - pre[0]))
        v_post = (obs[post[-1]] - obs[post[0]]) / max(1.0, float(post[-1] - post[0]))
        is_airborne = (v_pre[1] < -1.5) or (v_post[1] > 1.5)
        if not is_airborne and gap >= int(round(0.75 * fps)):
            c0, c1 = cams[fid_to_i[f0]], cams[fid_to_i[f1]]
            if c0 is not None and c1 is not None:
                pa = ray_plane_intersect_z(obs[f0], *c0, max(BALL_RADIUS_M, obs_h.get(f0, 0.25)), k1=float(k1s[fid_to_i[f0]]))
                pb = ray_plane_intersect_z(obs[f1], *c1, max(BALL_RADIUS_M, obs_h.get(f1, 0.35)), k1=float(k1s[fid_to_i[f1]]))
                if pa is not None and pb is not None and float(np.linalg.norm(pb[:2] - pa[:2])) >= 8.0:
                    is_airborne = True
        if not is_airborne:
            continue
        candidates.append(
            {
                "f0": f0,
                "f1": f1,
                "gap_l": gap_l,
                "gap_r": gap_r,
                "pre": pre,
                "post": post,
            }
        )
    return candidates, islands


def _sim_aero(p0: np.ndarray, v0: np.ndarray, kd: float, aero: np.ndarray, n_span: int, dt: float) -> np.ndarray:
    """Fast scalar RK2 midpoint integrator for 3D soccer ball flight with drag and Magnus curve."""
    pos = np.empty((n_span, 3), dtype=np.float64)
    px, py, pz = float(p0[0]), float(p0[1]), float(p0[2])
    vx, vy, vz = float(v0[0]), float(v0[1]), float(v0[2])
    ax_m, ay_m, az_m = float(aero[0]), float(aero[1]), float(aero[2])
    pos[0, 0], pos[0, 1], pos[0, 2] = px, py, pz
    hdt = 0.5 * dt
    for i in range(1, n_span):
        sp = math.sqrt(vx * vx + vy * vy + vz * vz)
        a1x = -kd * sp * vx + (vy * az_m - vz * ay_m)
        a1y = -kd * sp * vy + (vz * ax_m - vx * az_m)
        a1z = -9.81 - kd * sp * vz + (vx * ay_m - vy * ax_m)
        vmx, vmy, vmz = vx + hdt * a1x, vy + hdt * a1y, vz + hdt * a1z
        spm = math.sqrt(vmx * vmx + vmy * vmy + vmz * vmz)
        a2x = -kd * spm * vmx + (vmy * az_m - vmz * ay_m)
        a2y = -kd * spm * vmy + (vmz * ax_m - vmx * az_m)
        a2z = -9.81 - kd * spm * vmz + (vmx * ay_m - vmy * ax_m)
        px += dt * vmx
        py += dt * vmy
        pz += dt * vmz
        vx += dt * a2x
        vy += dt * a2y
        vz += dt * a2z
        pos[i, 0], pos[i, 1], pos[i, 2] = px, py, pz
    return pos


def _keep_contiguous_runs(
    items: Sequence[Tuple[int, np.ndarray, float, float]], *, max_gap: int = 2, min_len: int = 4
) -> List[Tuple[int, np.ndarray, float, float]]:
    """Drop isolated stray blips; keep only temporally coherent recovered runs."""
    if not items:
        return []
    ordered = sorted(items, key=lambda x: x[0])
    runs: List[List[Tuple[int, np.ndarray, float, float]]] = [[ordered[0]]]
    for item in ordered[1:]:
        if item[0] - runs[-1][-1][0] <= max_gap + 1:
            runs[-1].append(item)
        else:
            runs.append([item])
    kept: List[Tuple[int, np.ndarray, float, float]] = []
    for run in runs:
        if len(run) >= min_len:
            kept.extend(run)
    return kept


def _recover_single_gap(
    cand: Dict[str, Any],
    *,
    raw_dir: Path,
    recs: Sequence[Dict[str, Any]],
    fid_to_i: Dict[int, int],
    cams: Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    k1s: np.ndarray,
    obs: Dict[int, np.ndarray],
    obs_h: Dict[int, float],
    fps: float,
    img_wh: Tuple[int, int],
    workers: int = 1,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """Attempt ballistic + homography-registered motion recovery on one candidate gap."""
    f0, f1 = int(cand["f0"]), int(cand["f1"])
    gap_l, gap_r = int(cand["gap_l"]), int(cand["gap_r"])
    gap_ids = list(range(f0, f1 + 1))
    n_span = len(gap_ids)
    dt = 1.0 / float(fps)
    W, H = int(img_wh[0]), int(img_wh[1])

    report: Dict[str, Any] = {
        "arc_span": [f0, f1],
        "gap_frames": [gap_l + 1, gap_r - 1],
        "accepted": False,
        "n_recovered": 0,
    }

    def reject(reason: str) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
        report["reject_reason"] = reason
        return {}, report

    # Fill any rare single missing camera inside the span from nearest neighbor.
    span_cams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    valid_local = [k for k, fid in enumerate(gap_ids) if cams[fid_to_i[fid]] is not None]
    if not valid_local:
        return reject("no_cameras")
    for k, fid in enumerate(gap_ids):
        c = cams[fid_to_i[fid]]
        if c is None:
            nearest = min(valid_local, key=lambda j: abs(j - k))
            c = cams[fid_to_i[gap_ids[nearest]]]
        span_cams.append(c)

    K_all = np.stack([c[0] for c in span_cams])
    R_all = np.stack([c[1] for c in span_cams])
    C_all = np.stack([c[2] for c in span_cams])
    k1_all = np.array([float(k1s[fid_to_i[f]]) for f in gap_ids], dtype=np.float64)
    PM_all = K_all @ R_all
    PM_inv = np.linalg.inv(PM_all)

    def proj_vec(pts: np.ndarray, sub: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        if sub is not None:
            K, R, C, k1, p = K_all[sub], R_all[sub], C_all[sub], k1_all[sub], pts[sub]
        else:
            K, R, C, k1, p = K_all, R_all, C_all, k1_all, pts
        xc = np.einsum("nij,nj->ni", R, p - C)
        z = np.maximum(xc[:, 2], 0.5)
        xn, yn = xc[:, 0] / z, xc[:, 1] / z
        fac = 1.0 + k1 * (xn * xn + yn * yn)
        return np.column_stack([K[:, 0, 0] * (xn * fac) + K[:, 0, 2], K[:, 1, 1] * (yn * fac) + K[:, 1, 2]]), z

    flank_fids = list(cand["pre"]) + list(cand["post"])
    flank_rel = np.array([f - f0 for f in flank_fids], dtype=int)
    flank_uv = np.array([obs[f] for f in flank_fids], dtype=np.float64)
    flank_sig = np.full(len(flank_fids), 1.5, dtype=np.float64)
    h_fids = [f for f in flank_fids if f in obs_h]
    h_rel = np.array([f - f0 for f in h_fids], dtype=int)
    h_val = np.array([obs_h[f] for f in h_fids], dtype=np.float64)

    pa = ray_plane_intersect_z(obs[f0], *span_cams[0], max(BALL_RADIUS_M, obs_h.get(f0, 0.25)), k1=float(k1_all[0]))
    pb = ray_plane_intersect_z(obs[f1], *span_cams[-1], max(BALL_RADIUS_M, obs_h.get(f1, 0.35)), k1=float(k1_all[-1]))
    if pa is None or pb is None or not np.isfinite([pa, pb]).all():
        return reject("invalid_endpoint_ray")
    if float(np.linalg.norm(pa[:2])) > 140.0 or float(np.linalg.norm(pb[:2])) > 140.0:
        return reject("endpoint_out_of_bounds")

    def fit_aero(
        fit_rel: np.ndarray,
        fit_uv: np.ndarray,
        fit_sig: np.ndarray,
        x_init: Optional[np.ndarray] = None,
        max_nfev: int = 120,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        T = (n_span - 1) * dt
        if x_init is None:
            v0_init = (pb - pa) / max(T, 0.1)
            v0_init[:2] *= 1.35
            v0_init[2] = (v0_init[2] + 0.5 * 9.81 * T) * 1.15
            x_init = np.r_[pa, v0_init, 0.012, 0.0, 0.0, 0.0]
        lb = np.r_[pa - [6.0, 6.0, 0.5], [-45.0, -45.0, 1.0], 0.004, -0.35, -0.35, -0.35]
        ub = np.r_[pa + [6.0, 6.0, 2.5], [45.0, 45.0, 36.0], 0.025, 0.35, 0.35, 0.35]
        x0 = np.clip(x_init, lb + 1e-4, ub - 1e-4)

        def res(x: np.ndarray) -> np.ndarray:
            pts = _sim_aero(x[:3], x[3:6], float(x[6]), x[7:10], n_span, dt)
            uv, _ = proj_vec(pts, fit_rel)
            r_uv = ((uv - fit_uv) / fit_sig[:, None]).ravel()
            r_h = (pts[h_rel, 2] - h_val) / 1.2 if len(h_rel) else np.zeros(0, dtype=np.float64)
            return np.r_[r_uv, r_h, (x[6] - 0.012) / 0.006, x[7:10] / 0.15]

        sol = least_squares(res, x0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0, max_nfev=max_nfev)
        if not np.isfinite(sol.x).all():
            return None
        pts = _sim_aero(sol.x[:3], sol.x[3:6], float(sol.x[6]), sol.x[7:10], n_span, dt)
        uv, depth = proj_vec(pts)
        return sol.x, pts, uv, depth

    # Pass 1: Predict ballistic corridor strictly from flanking detections.
    fit1 = fit_aero(flank_rel, flank_uv, flank_sig, max_nfev=120)
    if fit1 is None:
        return reject("flank_fit_failed")
    x_fit1, pts0, uv0, depth0 = fit1
    flank_err0 = np.linalg.norm(uv0[flank_rel] - flank_uv, axis=1)
    z_max0 = float(pts0[:, 2].max())
    v_max0 = float(np.linalg.norm(np.diff(pts0, axis=0), axis=1).max() * fps)
    if float(np.median(flank_err0)) > 8.0 or not (1.2 <= z_max0 <= 25.0) or v_max0 > 42.0:
        return reject("flank_ballistics_implausible")

    k_start = gap_l - f0 + 1
    k_end = gap_r - f0 - 1
    in_frame_ks = [k for k in range(k_start, k_end + 1) if 4 <= uv0[k, 0] < W - 4 and 4 <= uv0[k, 1] < H - 4]
    if len(in_frame_ks) < 8:
        return reject("predicted_offscreen")

    # Verify source images exist on disk before probing.
    if not (raw_dir / recs[fid_to_i[gap_ids[in_frame_ks[0]]]]["image"]).is_file():
        return reject("missing_source_images")

    # Each measurement only reads a few neighboring images. Keep the arrays
    # shared and bounded, and collect observations in time order before each fit.
    @lru_cache(maxsize=16 + 2 * workers)
    def get_im_gray(fid: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        p = raw_dir / recs[fid_to_i[fid]]["image"]
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        return None if im is None else (im, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))

    def measurements(fn):
        indices = range(k_start, k_end + 1)
        if workers <= 1:
            return list(map(fn, indices))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, indices))

    # Pass 2: Homography + LK background-registered motion probing along corridor.
    half = 64
    shifts = (-4, -3, 3, 4) if fps >= 35.0 else (-3, -2, 2, 3)

    def probe(k):
        fid = gap_ids[k]
        cx, cy = float(uv0[k, 0]), float(uv0[k, 1])
        if not (-20.0 <= cx < W + 20.0 and -20.0 <= cy < H + 20.0):
            return []
        icx, icy = int(round(np.clip(cx, 0, W - 1))), int(round(np.clip(cy, 0, H - 1)))
        left, top = max(0, icx - half), max(0, icy - half)
        right, bot = min(W, icx + half), min(H, icy + half)
        pw, ph = right - left, bot - top
        if pw < 24 or ph < 24:
            return []
        pair = get_im_gray(fid)
        if pair is None:
            return []
        im, gray = pair
        r_l, r_t = max(0, icx - half - 96), max(0, icy - half - 96)
        r_r, r_b = min(W, icx + half + 96), min(H, icy + half + 96)
        corners = cv2.goodFeaturesToTrack(gray[r_t:r_b, r_l:r_r], 120, 0.005, 7)
        bgs: List[np.ndarray] = []
        pts_c = corners[:, 0, :] + np.array([r_l, r_t], np.float32) if corners is not None and len(corners) >= 6 else None
        hom_c = np.c_[pts_c, np.ones(len(pts_c), np.float32)] if pts_c is not None else None
        for sh in shifts:
            nk = k + sh
            if not (0 <= nk < n_span):
                continue
            npair = get_im_gray(gap_ids[nk])
            if npair is None:
                continue
            nim, ngray = npair
            Hmat = PM_all[nk] @ PM_inv[k]
            warped = None
            if pts_c is not None and hom_c is not None:
                guess = hom_c @ Hmat.T
                guess = (guess[:, :2] / guess[:, 2:3]).astype(np.float32).reshape(-1, 1, 2)
                moved, ok, _ = cv2.calcOpticalFlowPyrLK(
                    gray,
                    ngray,
                    pts_c.reshape(-1, 1, 2),
                    guess,
                    winSize=(15, 15),
                    maxLevel=2,
                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                )
                vld = ok[:, 0] > 0
                if int(vld.sum()) >= 6:
                    m, _ = cv2.estimateAffinePartial2D(
                        moved[vld], pts_c[vld].reshape(-1, 1, 2), ransacReprojThreshold=2.0
                    )
                    if m is not None:
                        m[:, 2] -= [left, top]
                        warped = cv2.warpAffine(
                            nim, m, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                        )
            if warped is None:
                # Fallback to calibrated camera homography directly on low-texture sky/wall patches.
                T_shift = np.array([[1.0, 0.0, float(left)], [0.0, 1.0, float(top)], [0.0, 0.0, 1.0]])
                H_patch = Hmat @ T_shift
                warped = cv2.warpPerspective(
                    nim,
                    H_patch,
                    (pw, ph),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            bgs.append(warped)
        if len(bgs) < 2:
            return []
        bg = np.median(np.stack(bgs, axis=0), axis=0)
        ref = im[top:bot, left:right].astype(np.float32)
        delta = np.sqrt(np.mean((ref - bg) ** 2, axis=2))
        r_px = float(K_all[k, 0, 0] * BALL_RADIUS_M / max(float(depth0[k]), 1.0))
        sig = max(1.2, min(4.0, r_px * 0.9))
        smooth = cv2.GaussianBlur(delta, (0, 0), sig)
        ks = max(5, int(round(r_px * 2.5)) | 1)
        dil = cv2.dilate(smooth, np.ones((ks, ks), np.uint8))
        med_d = float(np.median(smooth))
        mad_d = float(np.median(np.abs(smooth - med_d))) + 1e-3
        thr = max(12.0, med_d + 4.5 * mad_d)
        peaks = np.argwhere((smooth == dil) & (smooth >= thr))
        cands: List[Tuple[float, float, float, float]] = []
        max_area = max(45, int(round(math.pi * (r_px * 3.0 + 3.0) ** 2)))
        for py, px in peaks:
            val = float(smooth[py, px])
            snr = (val - med_d) / mad_d
            y0, y1 = max(0, int(py) - 5), min(ph, int(py) + 6)
            x0, x1 = max(0, int(px) - 5), min(pw, int(px) + 6)
            sub = np.maximum(0.0, delta[y0:y1, x0:x1] - max(8.0, med_d + 2.0 * mad_d))
            s_sum = float(sub.sum())
            if s_sum <= 1e-3:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            u = float(left) + float((sub * xx).sum() / s_sum)
            v = float(top) + float((sub * yy).sum() / s_sum)
            area = int((delta[max(0, int(py) - 10) : min(ph, int(py) + 11), max(0, int(px) - 10) : min(pw, int(px) + 11)] > thr).sum())
            if area > max_area:
                continue
            cands.append((u, v, snr, val))
        cands.sort(key=lambda c: -c[2])
        return cands[:8]

    all_cands = measurements(probe)

    # Velocity-guided Viterbi DP from gap_l to gap_r.
    k_a, k_b = k_start - 1, k_end + 1
    nodes: Dict[int, List[Tuple[float, float, float, float]]] = {
        k_a: [(float(obs[gap_l][0]), float(obs[gap_l][1]), 50.0, 50.0)],
        k_b: [(float(obs[gap_r][0]), float(obs[gap_r][1]), 50.0, 50.0)],
    }
    for k in range(k_start, k_end + 1):
        nodes[k] = all_cands[k - k_start]

    dp: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]]]] = {(k_a, 0): (0.0, None)}
    for k in range(k_start, k_b + 1):
        for j, (u, v, snr, val) in enumerate(nodes[k]):
            dist0 = math.hypot(u - float(uv0[k, 0]), v - float(uv0[k, 1]))
            unary = min(snr, 20.0) * 1.2 - 0.04 * dist0
            best_sc = -1e9
            best_prev = None
            for pk in range(k - 1, k_a - 1, -1):
                step = k - pk
                if step > 10:
                    if all(len(nodes[m]) > 0 for m in range(pk + 1, k)) or step > 65:
                        break
                exp_du = float(uv0[k, 0] - uv0[pk, 0])
                exp_dv = float(uv0[k, 1] - uv0[pk, 1])
                max_err = 6.0 + 3.0 * min(step, 12) + 1.2 * max(0, step - 12)
                for pj, (pu, pv, _, _) in enumerate(nodes[pk]):
                    if (pk, pj) not in dp:
                        continue
                    err = math.hypot((u - pu) - exp_du, (v - pv) - exp_dv)
                    if err > max_err:
                        continue
                    sc = dp[(pk, pj)][0] + unary - 0.7 * err - 1.5 * (step - 1)
                    if sc > best_sc:
                        best_sc = sc
                        best_prev = (pk, pj)
            if best_prev is not None:
                dp[(k, j)] = (best_sc, best_prev)

    if (k_b, 0) not in dp:
        return reject("dp_unlinked")

    chain: List[Tuple[int, float, float, float, float]] = []
    cur: Optional[Tuple[int, int]] = (k_b, 0)
    while cur is not None:
        k, j = cur
        if k_start <= k <= k_end:
            u, v, snr, val = nodes[k][j]
            chain.append((k, u, v, snr, val))
        cur = dp[cur][1]
    chain.reverse()
    min_chain = max(8, int(0.30 * len(in_frame_ks)))
    mean_snr = float(np.mean([c[3] for c in chain])) if chain else 0.0
    med_val = float(np.median([c[4] for c in chain])) if chain else 0.0
    if len(chain) < min_chain or mean_snr < 10.0 or med_val < 10.0:
        return reject(f"weak_dp_chain(n={len(chain)},snr={mean_snr:.1f},val={med_val:.1f})")

    # Pass 2 refit with DP chain.
    rel2 = np.r_[flank_rel, [c[0] for c in chain]]
    uv_obs2 = np.vstack([flank_uv, [[c[1], c[2]] for c in chain]])
    sig2 = np.r_[flank_sig, np.full(len(chain), 2.5, dtype=np.float64)]
    fit2 = fit_aero(rel2, uv_obs2, sig2, x_init=x_fit1, max_nfev=80)
    if fit2 is None:
        return reject("pass2_fit_failed")
    x_fit2, _, uv2, _ = fit2

    # Pass 3: Tight subpixel `locate_ball` measurement along refined ballistic corridor.
    vel2 = np.gradient(uv2, axis=0)

    def refine(k):
        fid = gap_ids[k]
        cx, cy = float(uv2[k, 0]), float(uv2[k, 1])
        if not (4.0 <= cx < W - 4.0 and 4.0 <= cy < H - 4.0):
            return None
        pair = get_im_gray(fid)
        if pair is None:
            return None
        images: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]] = {0: (pair[0], None)}
        for sh in shifts:
            nk = k + sh
            if 0 <= nk < n_span:
                npair = get_im_gray(gap_ids[nk])
                if npair is not None:
                    images[sh] = (npair[0], PM_all[nk] @ PM_inv[k])
        found = locate_ball(images, uv2[k], vel2[k], half=26)
        if found is not None:
            pt, mass = found
            if math.hypot(float(pt[0]) - cx, float(pt[1]) - cy) <= 10.0 and mass >= 0.4:
                return fid, (np.asarray(pt, dtype=np.float64), float(mass))
        return None

    fine = dict(item for item in measurements(refine) if item is not None)
    get_im_gray.cache_clear()
    fine_fids = sorted(fine)
    if len(fine_fids) < max(8, int(0.30 * len(in_frame_ks))):
        return reject(f"few_fine_matches({len(fine_fids)})")

    # Final ballistic refit on flanking detections + fine subpixel measurements.
    rel3 = np.r_[flank_rel, [f - f0 for f in fine_fids]]
    uv_obs3 = np.vstack([flank_uv, [fine[f][0] for f in fine_fids]])
    sig3 = np.r_[flank_sig, np.full(len(fine_fids), 1.5, dtype=np.float64)]
    fit3 = fit_aero(rel3, uv_obs3, sig3, x_init=x_fit2, max_nfev=80)
    if fit3 is None:
        return reject("final_fit_failed")
    _, pts3, uv3, depth3 = fit3

    # Strict acceptance gates (zero false positives on empty stands or offscreen flights).
    flank_err3 = np.linalg.norm(uv3[flank_rel] - flank_uv, axis=1)
    flank_p50 = float(np.median(flank_err3))
    flank_p80 = float(np.percentile(flank_err3, 80))
    flank_p95 = float(np.percentile(flank_err3, 95))
    raw_inliers: List[Tuple[int, np.ndarray, float, float]] = []
    for fid in fine_fids:
        k = fid - f0
        pt, mass = fine[fid]
        err = float(np.linalg.norm(uv3[k] - pt))
        if err <= 6.0 and 4.0 <= pt[0] < W - 4.0 and 4.0 <= pt[1] < H - 4.0:
            raw_inliers.append((fid, pt, mass, err))

    inliers = _keep_contiguous_runs(raw_inliers, max_gap=2, min_len=4)
    in_frame_final = sum(1 for k in range(k_start, k_end + 1) if 4.0 <= uv3[k, 0] < W - 4.0 and 4.0 <= uv3[k, 1] < H - 4.0)
    min_inliers = max(8, int(0.35 * max(1, in_frame_final)))
    z_max3 = float(pts3[:, 2].max())
    z_min3 = float(pts3[:, 2].min())
    v_max3 = float(np.linalg.norm(np.diff(pts3, axis=0), axis=1).max() * fps)
    inlier_errs = [x[3] for x in inliers]
    inlier_masses = [x[2] for x in inliers]
    inlier_p50 = float(np.median(inlier_errs)) if inlier_errs else 999.0
    inlier_p95 = float(np.percentile(inlier_errs, 95)) if inlier_errs else 999.0
    med_mass = float(np.median(inlier_masses)) if inlier_masses else 0.0

    report.update(
        {
            "n_inframe_gap": in_frame_final,
            "n_recovered": len(inliers),
            "flank_p50_px": round(flank_p50, 2),
            "flank_p80_px": round(flank_p80, 2),
            "flank_p95_px": round(flank_p95, 2),
            "reproj_p50_px": round(inlier_p50, 2),
            "reproj_p95_px": round(inlier_p95, 2),
            "median_mass": round(med_mass, 2),
            "z_max_est_m": round(z_max3, 2),
            "v_max_est_mps": round(v_max3, 2),
        }
    )

    if len(inliers) < min_inliers:
        return reject(f"low_inlier_coverage({len(inliers)}/{in_frame_final})")
    if flank_p50 > 4.5 or flank_p80 > 9.0 or flank_p95 > 18.0:
        return reject(f"flank_degraded(p50={flank_p50:.2f}px,p80={flank_p80:.2f}px,p95={flank_p95:.2f}px)")
    if inlier_p50 > 3.5 or inlier_p95 > 7.5:
        return reject(f"high_reproj(p50={inlier_p50:.2f}px,p95={inlier_p95:.2f}px)")
    if med_mass < 1.2:
        return reject(f"low_motion_mass({med_mass:.2f})")
    if not (1.2 <= z_max3 <= 25.0) or z_min3 < -0.5 or v_max3 > 42.0:
        return reject(f"implausible_physics(zmax={z_max3:.2f},zmin={z_min3:.2f},vmax={v_max3:.1f})")

    recovered: Dict[int, Dict[str, Any]] = {}
    for fid, pt, mass, err in inliers:
        k = fid - f0
        r_px = float(K_all[k, 0, 0] * BALL_RADIUS_M / max(float(depth3[k]), 1.0))
        replaces_outlier = fid in obs and float(np.linalg.norm(obs[fid] - pt)) > 25.0
        recovered[fid] = {
            "uv": [round(float(pt[0]), 3), round(float(pt[1]), 3)],
            "radius_px": round(r_px, 2),
            "mass": round(float(mass), 2),
            "reproj_px": round(float(err), 3),
            "source": "ballistic_motion_recovery",
            "gap_span": [f0, f1],
            "replaces_outlier": bool(replaces_outlier),
        }

    report["accepted"] = True
    return recovered, report


def recover_airborne_ball_gaps(
    raw_dir: Path,
    recs: List[Dict[str, Any]],
    fps: float,
    *,
    json_paths: Optional[Sequence[Path]] = None,
    cams: Optional[Sequence[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]] = None,
    k1s: Optional[np.ndarray] = None,
    skip_if_present: bool = True,
    dry_run: bool = False,
    workers: int = 1,
) -> Dict[str, Any]:
    """Recover airborne balls lost against cluttered backgrounds across long same-shot gaps.

    Writes non-destructive `ball_recovered` fields into `raw_dir/*.json` without modifying
    `ball.bbox_xyxy` (preserving Method 1 camera cache keys and raw detector provenance).
    """
    t0 = time.perf_counter()
    if not recs or not math.isfinite(fps) or fps <= 0:
        return {"enabled": True, "n_gaps_probed": 0, "n_gaps_accepted": 0, "n_frames_recovered": 0, "gaps": []}

    fids = [int(r["frame_id"]) for r in recs]
    fid_to_i = {f: i for i, f in enumerate(fids)}
    sm_cams = list(cams) if cams is not None else smooth_cameras_shot_aware(recs)
    k1_arr = np.asarray(k1s, dtype=np.float64) if k1s is not None else parse_frame_k1_list(recs)

    obs: Dict[int, np.ndarray] = {}
    obs_h: Dict[int, float] = {}
    for r in recs:
        f = int(r["frame_id"])
        uv = _raw_ball_2d(r)
        if uv is not None:
            obs[f] = uv
            h = parse_frame_ball_height(r)
            if h is not None:
                obs_h[f] = float(h)

    candidates, _ = _find_airborne_gap_candidates(fids, fid_to_i, sm_cams, k1_arr, obs, obs_h, fps)
    if not candidates:
        return {
            "enabled": True,
            "n_gaps_probed": 0,
            "n_gaps_accepted": 0,
            "n_frames_recovered": 0,
            "gaps": [],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    wh = recs[0].get("image_wh")
    if not wh:
        im0 = cv2.imread(str(raw_dir / recs[0]["image"]), cv2.IMREAD_COLOR)
        if im0 is None:
            return {"enabled": True, "n_gaps_probed": 0, "n_gaps_accepted": 0, "n_frames_recovered": 0, "gaps": []}
        wh = [im0.shape[1], im0.shape[0]]
    img_wh = (int(wh[0]), int(wh[1]))

    all_recovered: Dict[int, Dict[str, Any]] = {}
    gap_reports: List[Dict[str, Any]] = []
    reused_count = 0

    for cand in candidates:
        g_lo, g_hi = cand["gap_l"] + 1, cand["gap_r"] - 1
        existing = [
            f for f in range(g_lo, g_hi + 1) if isinstance(recs[fid_to_i[f]].get("ball_recovered"), dict)
        ]
        if skip_if_present and len(existing) >= max(8, int(0.30 * (g_hi - g_lo + 1))):
            reused_count += len(existing)
            gap_reports.append(
                {
                    "arc_span": [cand["f0"], cand["f1"]],
                    "gap_frames": [g_lo, g_hi],
                    "accepted": True,
                    "reused": True,
                    "n_recovered": len(existing),
                }
            )
            continue

        rec_map, rep = _recover_single_gap(
            cand,
            raw_dir=raw_dir,
            recs=recs,
            fid_to_i=fid_to_i,
            cams=sm_cams,
            k1s=k1_arr,
            obs=obs,
            obs_h=obs_h,
            fps=fps,
            img_wh=img_wh,
            workers=workers,
        )
        gap_reports.append(rep)
        if rep["accepted"]:
            all_recovered.update(rec_map)

    if not dry_run:
        paths_by_fid = {int(r["frame_id"]): p for p, r in zip(json_paths, recs)} if json_paths is not None else None
        for i, r in enumerate(recs):
            fid = fids[i]
            changed = False
            if fid in all_recovered:
                r["ball_recovered"] = all_recovered[fid]
                changed = True
            elif not skip_if_present and "ball_recovered" in r:
                r.pop("ball_recovered", None)
                changed = True
            if changed:
                p = paths_by_fid[fid] if paths_by_fid is not None else (raw_dir / f"{fid:011d}.json")
                if not p.exists():
                    matches = list(raw_dir.glob(f"*{fid}.json"))
                    if matches:
                        p = matches[0]
                if p.exists():
                    p.write_text(json.dumps(r, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    n_acc = sum(1 for g in gap_reports if g.get("accepted"))
    n_rec = len(all_recovered) + reused_count
    if n_rec:
        print(
            f"[stage_preprocess] Method 3 crowd-ball recovery: {n_acc}/{len(gap_reports)} airborne gap(s) "
            f"accepted ({n_rec} frames recovered, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return {
        "enabled": True,
        "n_gaps_probed": len(gap_reports),
        "n_gaps_accepted": n_acc,
        "n_frames_recovered": n_rec,
        "gaps": gap_reports,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
