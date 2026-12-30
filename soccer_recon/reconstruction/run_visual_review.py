"""Shared source/render review for Chat, headless model calls and frozen replays.

Chat and API differ only in who fills each reply.json. No provider is resolved
when reproducing a frozen bundle. Never overwrite the initial reconstruction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .latency import timed
from .review_actions import (
    CHECK_PROMPT,
    JOINT_PROMPT,
    EDIT_PROMPT,
    VERIFY_PROMPT,
    add_targets,
    audit,
    checked_reply,
    pose_focus,
)
from .review_bundle import freeze_review, restore_review, source_digest
from .visual_review import export, fit, install_viewer, prepare, read, write


def _actor_ids(value: str) -> list[str]:
    ids = [item.strip() for item in value.split(",")]
    if not all(ids):
        raise argparse.ArgumentTypeError("Empty track ID. Use a single ID or a list such as p2,p7.")
    return ids


def add_review_arguments(parser):
    parser.add_argument(
        "--review-base",
        "--base-dir",
        type=Path,
        help="Initial solve to review, skipping perception and planning",
    )
    parser.add_argument(
        "--review-bundle",
        type=Path,
        help="Restore validated observations and solution, without model calls",
    )
    parser.add_argument(
        "--refit-review", action="store_true", help="Recompute the fit from the bundle observations"
    )
    parser.add_argument(
        "--refresh-pitch",
        action="store_true",
        help="Rebuild turf and remove perimeter boards from a bundle, preserving its solved motion",
    )
    parser.add_argument(
        "--review-rounds",
        type=int,
        default=2,
        help="Maximum joint correction rounds. Use 1 for a single fit plus read-only verification.",
    )
    parser.add_argument("--review-window", type=int, default=60, help="Source frames per review window")
    parser.add_argument(
        "--review-actor",
        action="extend",
        type=_actor_ids,
        metavar="ID[,ID...]",
        help="Prioritize original tracks for continuous side and rear review. "
        "Separate IDs with commas or repeat this option.",
    )
    parser.add_argument("--review-steps", type=int, help="Fitting iterations (default 260 or archived count)")
    parser.add_argument(
        "--freeze-review",
        type=Path,
        help="Destination for the portable bundle (default WORK_DIR/review_bundle)",
    )


def _check_clip(meta, args):
    for arg, key in (("frame_start", "first_frame"), ("frame_end", "last_frame"), ("fps", "fps")):
        want = getattr(args, arg, None)
        if want is not None and want != meta[key]:
            raise ValueError(f"{arg}={want} differs from the source value {meta[key]}")


def _sha(path: Path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _export(base, folder, args, *, sequence_id=None, legacy_boards=False):
    export(
        base,
        folder,
        sequence_id=sequence_id,
        glb=not args.no_glb,
        offline=args.export_offline_html,
        videos=args.render_videos,
        legacy_boards=legacy_boards,
    )
    if args.export_offline_html:
        name = Path(read(folder / "evidence.json").get("offline_name", "replay_offline")).name
        shutil.copyfile(folder / (name + ".html"), folder / "web/offline_replay.html")
    if not (folder / "vlm_plan.json").exists():
        shutil.copyfile(base / "vlm_plan.json", folder / "vlm_plan.json")
    for img in (folder / "qa").glob("*.jpg"):
        shutil.copyfile(img, folder / "web/qa" / img.name)
    gait = folder / "qa/gait_audit.json"
    if gait.is_file():
        shutil.copyfile(gait, folder / "web/qa" / gait.name)


def _complete(folder, report):
    write(folder / "review_run.json", report, True)
    files = [
        "web/" + name
        for name in (
            "data.json",
            "motion.json",
            "tracks.csv",
            "trajectory.csv",
            "camera.json",
            "smplx_anim.bin",
            "players_appearance.json",
            "scene.glb",
            "pitch_rgb.jpg",
            "visual_review.json",
        )
    ]
    files += [
        "evidence.json",
        "team/review.json",
        "pose_review/review.json",
        "qa/pose_audit.json",
        "qa/gait_audit.json",
        "flight/review.json",
        "review_run.json",
    ]
    lines = [f"{_sha(folder / name)}  {name}\n" for name in files if (folder / name).is_file()]
    (folder / "prediction_lock.sha256").write_text("".join(lines), encoding="utf-8")
    print(f"[review] {report['mode']} complete. Serve {folder / 'web'}", flush=True)
    return report


def _has_legacy_pitch(meta):
    return "hasAdBoardsFar" in meta or "hasAdBoardsNear" in meta


def _updated_base(base, folder):
    """Give old solves the current pitch and viewer without touching the original files."""
    from soccer_recon.calibration.pitch_texture import rebuild_from_records

    dest = folder / "work/pitch_initial"
    web = dest / "web"
    complete = dest / "pitch_report.json"
    if complete.is_file():
        return dest, read(complete)
    web.mkdir(exist_ok=True, parents=True)
    for name in (
        "raw_jsons",
        "qa",
        "vlm_plan.json",
        "fitg_review.json",
        "web/frames",
        "web/motion.json",
        "web/camera.json",
        "web/smplx_anim.bin",
        "web/smplx_pbr_mesh.bin",
        "web/players_appearance.json",
        "web/fitg_review.json",
        *(p.relative_to(base) for pat in ("vlm_plan_chunk_*.json", "web/kit_*.png") for p in base.glob(pat)),
    ):
        if (base / name).exists() and not (dest / name).exists():
            (dest / name).symlink_to((base / name).resolve())
    data = read(base / "web/data.json")
    print("[review] Rebuilding the playing surface from calibrated source frames", flush=True)
    report = rebuild_from_records(base, web, data["frames"])
    meta = data["meta"]
    for key in ("hasAdBoardsFar", "hasAdBoardsNear"):
        meta.pop(key, None)
    meta.update(pitchTextureVersion=report["version"], hasGlb=False)
    install_viewer(web)
    write(web / "data.json", data)
    _save(complete, report)
    return dest, report


def reproduce(args):
    """Re-export frozen transforms by default. Optional re-fitting keeps its own numerical comparison."""
    if getattr(args, "review_actor", None):
        raise ValueError("--review-actor selects new views and cannot be used with --review-bundle")
    bundle = args.review_bundle.resolve()
    folder = args.work_dir.resolve()
    manifest = read(bundle / "manifest.json")
    _check_clip(manifest, args)
    if getattr(args, "video", None) or getattr(args, "raw_dir", None):
        raise ValueError("Use --images-dir for the original frames or --review-base for an existing solve")
    base = args.review_base.resolve() if args.review_base else folder.with_name(folder.name + "_initial")
    if not args.review_base and base.exists():
        raise FileExistsError(f"Use a new --work-dir or explicitly supply --review-base {base}")
    frozen = not args.refit_review
    refresh = args.refresh_pitch
    if refresh and not frozen:
        raise ValueError("--refresh-pitch keeps the frozen motion, omit --refit-review")
    if not frozen and args.review_steps is not None and args.review_steps < 1:
        raise ValueError("Solver steps must be positive")
    print(
        f"[review] Checking inputs and {'restoring the frozen fit' if frozen else 'refitting reviewed observations'}",
        flush=True,
    )
    manifest = restore_review(bundle, base, folder, images_dir=args.images_dir, reuse_solution=frozen)
    audit_file = folder / "qa/pose_audit.json"
    gait_file = folder / "qa/gait_audit.json"
    if not frozen:
        # A fresh numerical solution has not been compared to the source yet.
        prior = folder / "qa/prior"
        prior.mkdir(parents=True, exist_ok=True)
        for old in (audit_file, gait_file, *(folder / "qa").glob("qa_*.jpg")):
            if old.is_file():
                old.rename(prior / old.name)
    for d in ("qa", "work"):
        (folder / d).mkdir(exist_ok=True)
    if not frozen:
        settings = folder / "review_requests/config.json"
        steps = args.review_steps or (read(settings)["steps"] if settings.is_file() else 260)
        prepare(base, folder / "work")
        fit(base, folder, args.device, steps)
    if "web/scene.glb" not in manifest["reference_sha256"]:
        args.no_glb = True
    legacy_pitch = _has_legacy_pitch(read(base / "web/data.json")["meta"])
    rebuild_surface = refresh or (legacy_pitch and not frozen)
    if rebuild_surface:
        base, surface = _updated_base(base, folder)
        # Discard only restored copies. A saved team override would mask the new turf.
        for old in ("pitch_rgb.jpg", "ad_boards_near.jpg", "ad_boards_far.jpg"):
            (folder / "team" / old).unlink(missing_ok=True)
        # Old QA screenshots are observations of the previous surface.
        for image in (folder / "qa").glob("*.jpg"):
            image.unlink()
    legacy = legacy_pitch and not rebuild_surface
    _export(base, folder, args, sequence_id=manifest.get("sequence_id"), legacy_boards=legacy)
    checks = {}
    for name, expected in manifest["reference_sha256"].items():
        if refresh and name in ("web/data.json", "web/scene.glb", "web/pitch_rgb.jpg"):
            continue
        if name == "web/scene.glb" and args.no_glb:
            continue
        if not name.startswith("web/") or ".." in Path(name).parts:
            raise ValueError("Invalid output path in reference")
        path = folder / name
        if name == "web/data.json" and args.no_glb and "web/scene.glb" in manifest["reference_sha256"]:
            # The only intentional difference is the visibility of the GLB download.
            data = read(path)
            data["meta"]["hasGlb"] = True
            canonical = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
            checks[name] = hashlib.sha256(canonical).hexdigest() == expected
        else:
            checks[name] = path.is_file() and _sha(path) == expected
    mismatched = [k for k, ok in checks.items() if not ok]
    report = {
        "mode": "frozen" if frozen else "refit",
        "model_calls": 0,
        "bundle_format": manifest["format"],
        "bundle_sha256": _sha(bundle / "manifest.json"),
        "source_frames": manifest["frame_count"],
        "fps": manifest["fps"],
        "checked_files": checks,
        "different_files": mismatched,
    }
    if frozen and mismatched:
        write(folder / "review_run.json", report, True)
        raise ValueError(f"Re-export differs from the frozen reference: {mismatched}")
    if rebuild_surface:
        state = {
            "evidence": read(folder / "evidence.json"),
            "pose_review": read(folder / "pose_review/review.json"),
        }
        report.update(pitch_texture=surface, qa_frames=_qa(base, folder, state))
    if refresh:
        target = args.freeze_review or folder / "review_bundle"
        freeze_review(base, folder, target, portable=True)
        report.update(
            mode="pitch_refresh",
            source_bundle_sha256=report["bundle_sha256"],
            review_bundle=str(target),
            bundle_sha256=_sha(target / "manifest.json"),
        )
    if not frozen:
        report["steps"] = steps
    if audit_file.is_file():
        report["pose_audit"] = _audit_summary(read(audit_file))
    if gait_file.is_file():
        report["gait_audit"] = read(gait_file)["summary"]
    print(f"[review] {sum(checks.values())}/{len(checks)} files match the reference", flush=True)
    return _complete(folder, report)


def _save(path: Path, value):
    """Publish a checkpoint only after its complete JSON has reached disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    write(tmp, value, True)
    tmp.replace(path)


def _precompute(base, folder):
    """Prepare silhouette crops while rendering. Never reuse a partially written archive."""
    cache = folder / "work"
    with timed(folder, "measurements"), tempfile.TemporaryDirectory(dir=cache) as tmp:
        prepare(base, Path(tmp))
        (Path(tmp) / "measurements.npz").replace(cache / "measurements.npz")


def _packs(base, replay, dest, window, ids=None, *, previous=None, prior_checks=(), actor_ids=(),
           publish, precompute=None):
    from .review_gait import gait_report
    from .review_images import make_review_pack

    index = dest / "windows.json"
    animation = replay / "web/smplx_anim.bin"
    digest = _sha(animation) if animation.is_file() else None
    if index.exists():
        entries = read(index)
        if any(row["animation_sha256"] != digest for row in entries):
            raise ValueError("Animation changed after visual capture. Use a fresh review directory.")
        if ids is not None and [f for row in entries for f in row["frame_ids"]] != ids:
            raise ValueError("Detail requests changed after capture. Use a fresh review directory.")
        packs = [{**row, "images": [dest / p for p in row["images"]]} for row in entries]
        for pack in packs:
            publish(pack)
        return packs
    # A model can finish before another browser worker fails. Bind those early
    # replies to the exact animation and requested frames even before windows.json.
    progress = dest / "capture.json"
    capture = {"animation_sha256": digest, "detail_frames": ids}
    if progress.exists() and read(progress) != capture:
        raise ValueError("Animation or detail frames changed during capture. Use a fresh review directory.")
    _save(progress, capture)
    focus, events = pose_focus(base, replay, previous, prior_checks)
    prior = dest.parent / "gait_audit.json"
    gait = read(prior) if ids is not None and prior.is_file() else None
    if gait is None or gait.get("animation_sha256") != digest:
        gait = gait_report(replay / "web", mesh=True)
        gait["animation_sha256"] = digest
        gait["reviewed_intervals"] = (previous or {}).get("pose_review", {}).get("gait", [])
    # The gait mesh checker may use fork. Start background threads only after it returns.
    if precompute:
        precompute()

    def finish(pack):
        pack["animation_sha256"] = digest
        # Every event belongs to one source frame, and thus to exactly one window.
        for row in pack["brief"].get("gait_alerts", []):
            events.setdefault((row["frame_id"], row["id"]), []).append(row["reason"])
        add_targets(pack, events)
        _save(pack["images"][0].parent / "brief.json", pack["brief"])
        publish(pack)

    packs = make_review_pack(
        base, replay, dest, frames_per_window=window, frame_ids=ids, dense=True,
        focus=focus, actor_ids=actor_ids or None, gait=gait, on_window=finish,
    )
    _save(dest / "gait_audit.json", gait)
    _save(index, [{**p, "images": [str(i.relative_to(dest)) for i in p["images"]]} for p in packs])
    progress.unlink(missing_ok=True)
    return packs


def _retry_prompt(base_text: str, raw: str, exc: Exception) -> str:
    snippet = raw.strip()
    if len(snippet) > 12000:
        snippet = snippet[:11800] + "\n...[truncated]..."
    return (
        base_text
        + "\n上次 JSON 校验未通过。请保留有效观测，只修正报错位置并输出完整合规的 JSON（仍须包含 pose_checks 等必填字段）。\n"
        + f"校验报错：{str(exc)[:450]}\n"
        + (f"上次输出：\n{snippet}" if snippet else "上次输出为空。")
    )


def _prompt(pack, previous, *, final, detail, joint):
    from .review_schema import REVIEW_SYSTEM_PROMPT, review_user_prompt

    text = review_user_prompt(pack, previous=None if final else previous)
    if detail:
        text += "\n本次是增补细图。请直接给出有依据的修订，仍不可辨认的位置保留不确定性。请勿再次请求细图。"
    system = REVIEW_SYSTEM_PROMPT
    if pack["brief"].get("pose_targets"):
        system = ("" if final else system) + CHECK_PROMPT + (VERIFY_PROMPT if final else EDIT_PROMPT)
        if final:
            text = "仅验收实际渲染。核对原片与当前结果，按目标逐项报告。\n" + text.split("\n", 1)[1]
    if joint and not final and not detail:
        system += JOINT_PROMPT
    path = pack["images"][0].parent
    for name, body in (("system.txt", system), ("prompt.txt", text)):
        file = path / name
        if file.exists():
            if file.read_text(encoding="utf-8") != body:
                raise ValueError(f"Prompt changed during review: {file}. Start a fresh review.")
        else:
            file.write_text(body, encoding="utf-8")
    return system, text


def _review_windows(args, source, previous, request, tag, *, base, replay, root, prior_checks,
                    actors, concurrency, mock, joint, final=False, ids=None, prior_patches=()):
    """Publish complete windows immediately. Always validate and merge in source order."""
    from .review_schema import merge_reviews

    folder = root.parent
    detail = ids is not None
    workers = max(1, int(concurrency or 1))
    parallel = request is not None and workers > 1
    results = {}
    prompts = {}
    measurement = None

    def check(raw, pack):
        return checked_reply(raw, pack, source, previous=previous, final=final, detail=detail, mock=mock)

    def query(pack, prior, *, conflict=None):
        path = pack["images"][0].parent
        system, text = prompts[path]
        request_id = f"{tag}/{path.name}"
        prompt = _retry_prompt(text, *conflict) if conflict else text
        attempts = ("merge_retry",) if conflict else (1, 2)
        for attempt in attempts:
            if attempt != 1:
                (path / "retry_prompt.txt").write_text(prompt, encoding="utf-8")
            with timed(folder, tag + "/api"):
                raw = request(system, prompt, pack["images"], f"{request_id}/{attempt}")
            (path / f"response_{attempt}.txt").write_text(raw, encoding="utf-8")
            try:
                patch = check(raw, pack)
                if not final:
                    merge_reviews([*prior_patches, *prior, patch], source, previous=previous)
            except (TypeError, KeyError, ValueError) as exc:
                if attempt != 1:
                    raise ValueError(f"Invalid visual review {request_id}: {exc}") from exc
                prompt = _retry_prompt(text, raw, exc)
                continue
            _save(path / "reply.json", {"pose_checks": patch["pose_checks"]} if final else patch)
            return patch, raw

    def publish(pack):
        if final and not pack["brief"].get("pose_targets"):
            return
        path = pack["images"][0].parent
        prompts[path] = _prompt(pack, previous, final=final, detail=detail, joint=joint)
        reply = path / "reply.json"
        if not reply.exists():
            if parallel:
                results[path] = pool.submit(query, pack, ())
            elif request is None:
                _save(path / "ready.json", {"images": [i.name for i in pack["images"]],
                                            "animation_sha256": pack["animation_sha256"]})

    def precompute():
        nonlocal measurement
        if previous is None and not detail and len(source["frames"]) >= 64:
            if not (folder / "work/measurements.npz").exists():
                measurement = background.submit(_precompute, base, folder)

    with ThreadPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(max_workers=1) as background:
        with timed(folder, tag + "/pages"):
            packs = _packs(base, replay, root / tag, args.review_window, ids, previous=previous,
                           prior_checks=prior_checks, actor_ids=actors, publish=publish, precompute=precompute)
        if final:
            targets = [p for p in packs if p["brief"].get("pose_targets")]
        else:
            targets = packs
        if request is None and getattr(args, "wait_for_replies", 0):
            replies = [p["images"][0].parent / "reply.json" for p in targets]
            waiting = [str(p) for p in replies if not p.exists()]
            if waiting:
                _pending(folder, waiting, wait=True)
                with timed(folder, tag + "/chat_wait"):
                    stop = time.monotonic() + args.wait_for_replies
                    while waiting and time.monotonic() < stop:
                        time.sleep(min(0.5, max(0, stop - time.monotonic())))
                        waiting = [p for p in waiting if not Path(p).exists()]

        patches, missing = [], []
        for pack in targets:
            path = pack["images"][0].parent
            reply = path / "reply.json"
            if path in results:
                patch, raw = results[path].result()
                if not final:
                    try:
                        merge_reviews([*prior_patches, *patches, patch], source, previous=previous)
                    except (TypeError, KeyError, ValueError) as exc:
                        reply.unlink(missing_ok=True)
                        patch, _ = query(pack, patches, conflict=(raw, exc))
            elif reply.is_file():
                try:
                    patch = check(reply.read_text(encoding="utf-8"), pack)
                except (TypeError, KeyError, ValueError) as exc:
                    raise ValueError(f"Invalid saved evidence {reply}: {exc}") from exc
            elif request is None:
                missing.append(str(reply))
                continue
            else:
                patch, _ = query(pack, patches)
            patches.append(patch)
        if measurement is not None:
            measurement.result()
        if not missing:
            (root / "pending.json").unlink(missing_ok=True)
        return packs, patches, missing


def _pending(folder, missing, wait=False):
    path = folder / "review_requests/pending.json"
    _save(path, missing)
    action = "waiting for replies" if wait else "then repeat this command"
    print(
        f"[review] Chat: inspect system.txt, prompt.txt and all pose_sequence_*.jpg and gait_sequence_*.jpg. "
        f"Write {len(missing)} reply.json file(s), {action}. List: {path}",
        flush=True,
    )
    return {"mode": "pending", "replies": missing}


def _audit_summary(report):
    return {**{k: v for k, v in report.items() if k != "checks"}, "targets": len(report["checks"])}


def _gait_qa(folder, last):
    """Archive only evidence from the final animation, never a pre-fit screenshot."""
    from .review_gait import gait_report

    animation = folder / "web/smplx_anim.bin"
    digest = _sha(animation) if animation.is_file() else None
    gait = read(last / "gait_audit.json")
    page = None
    if digest and gait["animation_sha256"] == digest:
        page = next(iter(sorted(last.glob("window_*/gait_sequence_*.jpg"))), None)
    else:
        gait = gait_report(folder / "web", mesh=True)
        gait["animation_sha256"] = digest
    for dest in (folder / "qa", folder / "web/qa"):
        _save(dest / "gait_audit.json", gait)
        if page:
            shutil.copyfile(page, dest / "qa_gait.jpg")
    return gait["summary"]


def _qa(base, folder, state):
    from .review_images import make_review_pack

    ev = state["evidence"]
    pose = state["pose_review"]
    report = folder / "qa/pose_audit.json"
    checks = read(report)["checks"] if report.is_file() else []
    important = {f for f, _, _ in ev["contacts"]}
    important.update(row["frame_id"] for row in checks if "fix" in row.values())
    edited = {a["frame_id"] for k in ("annotations", "silhouette_bounds") for a in pose.get(k, [])}
    edited.update(k[0] for track in pose.get("head_orientations", []) for k in track["keyframes"])
    edited.update(row[key] for row in pose.get("gait", []) for key in ("start", "end"))
    frames = read(base / "web/data.json")["frames"]
    selected = []
    for candidates in (important, edited, {f["frameId"] for f in frames}):
        ids = sorted(candidates.difference(selected))
        count = min(8 - len(selected), len(ids))
        selected.extend(ids[round(i * (len(ids) - 1) / max(1, count - 1))] for i in range(count))
    selected.sort()
    focus, _ = pose_focus(base, folder, state, checks)
    (pack,) = make_review_pack(base, folder, folder / "qa/final", frame_ids=selected, dense=True, focus=focus)
    names = ["qa_verify.jpg", "qa_pose_mesh.jpg", "qa_ball.jpg", "qa_actors.jpg"]
    names.extend("qa_" + path.name for path in pack["images"][4:])
    for original, name in zip(pack["images"], names, strict=True):
        for directory in (folder / "qa", folder / "web/qa"):
            shutil.copyfile(original, directory / name)
    return selected


def _fit_inputs(state):
    return {**state, "evidence": {k: v for k, v in state["evidence"].items() if k != "notes"}}


def run_review(args, *, request: Callable | None = None, mock=False, concurrency: int = 1):
    """Resume a review from source-aligned requests, then save the fit and its review status."""
    from .review_schema import merge_reviews, write_review

    base, folder = args.review_base.resolve(), args.work_dir.resolve()
    if base == folder or (folder / "prediction_lock.sha256").exists():
        raise ValueError("Keep the initial replay and locked predictions in separate directories")
    steps = 260 if args.review_steps is None else args.review_steps
    if min(args.review_window, args.review_rounds, steps) < 1:
        raise ValueError("Window size, round count and solver steps must be positive")
    source = read(base / "web/data.json")
    frames = source["frames"]
    actors = sorted(set(getattr(args, "review_actor", None) or ()))
    known = {p.get("sourceId", p["id"]) for f in frames for p in f["players"]}
    if missing := sorted(set(actors) - known):
        raise ValueError(f"Unknown original track ID for --review-actor: {missing}")
    clip = {
        "first_frame": frames[0]["frameId"],
        "last_frame": frames[-1]["frameId"],
        "fps": source["meta"]["fps"],
    }
    _check_clip(clip, args)
    root = folder / "review_requests"
    checkpoint = root / "config.json"
    # Keep the original instructions for an interrupted legacy review.
    version = read(checkpoint).get("pose_review_version") if checkpoint.exists() else 4
    config = {
        "pose_review_version": 3 if version == 3 else 4,
        "review_actors": actors,
        **clip,
        "initial_data": _sha(base / "web/data.json"),
        "initial_mesh": _sha(base / "web/smplx_anim.bin"),
        "initial_plan": _sha(base / "vlm_plan.json"),
        "source": source_digest(base, frames),
        "window": args.review_window,
        "steps": steps,
        "rounds": args.review_rounds,
        "mock": mock,
    }
    if checkpoint.exists():
        if read(checkpoint) != config:
            raise ValueError("The input, window or fitting settings changed. Use a new review folder.")
    elif any((folder / name).exists() for name in ("web/data.json", "evidence.json", "work/solution.npz")):
        raise FileExistsError(f"Existing reconstruction in {folder}, specify a fresh review directory")
    _save(checkpoint, config)
    for name in ("work", "qa"):
        (folder / name).mkdir(exist_ok=True)
    if _has_legacy_pitch(source["meta"]):
        base, _ = _updated_base(base, folder)
    options = dict(base=base, root=root, actors=actors, concurrency=concurrency,
                   joint=config["pose_review_version"] >= 4, mock=mock)
    previous = None
    history = []
    assessment = {"checks": []}
    for number in range(1, args.review_rounds + 1):
        tag = f"round_{number:02d}"
        path = root / tag
        done = path / "done.json"
        if done.exists():
            previous = read(path / "merged.json")
            assessment = read(path / "audit.json")
            history.append(read(done))
            if not history[-1]["changed"]:
                break
            continue
        current = folder if previous else base
        print(f"[review] {tag}: comparing source images and original-camera WebGL render", flush=True)
        packs, patches, missing = _review_windows(
            args, source, previous, request, tag, replay=current, prior_checks=assessment["checks"], **options
        )
        if missing:
            return _pending(folder, missing)
        assessment = audit(packs, patches, source, mock)
        wanted = sorted({fid for patch in patches for fid in patch["detail_frames"]})
        if wanted:
            more, details, missing = _review_windows(
                args, source, previous, request, tag + "/detail", replay=current,
                prior_checks=assessment["checks"], ids=wanted, prior_patches=patches, **options,
            )
            if missing:
                return _pending(folder, missing)
            patches.extend(details)
            assessment = audit([*packs, *more], patches, source, mock)
        state = merge_reviews(patches, source, previous=previous)
        state = write_review(state, base, folder)
        # Evidence notes do not enter the solver or the WebGL scene. Keep the
        # notes in the bundle, but do not spend a whole fit on a caption edit.
        changed = previous is None or _fit_inputs(previous) != _fit_inputs(state)
        if changed:
            cache = folder / "work"
            if not (cache / "measurements.npz").exists():
                _precompute(base, folder)
            with timed(folder, tag + "/fit"):
                fit(base, folder, args.device, steps)
            with timed(folder, tag + "/preview"):
                export(base, folder, fast=True)
        if not changed and assessment["checks"]:
            assessment["animation_sha256"] = packs[0]["animation_sha256"]
        _save(path / "merged.json", state)
        _save(path / "audit.json", assessment)
        entry = {
            "round": number,
            "windows": len(packs),
            "detail_frames": wanted,
            "responses": len(patches),
            "changed": changed,
            "input_pose_audit": _audit_summary(assessment),
            "fit": read(folder / "qa/pose_fit.json")["after"],
        }
        _save(done, entry)
        previous = state
        history.append(entry)
        if not changed:
            break
    # An unchanged round already examined the exact final mesh. Never approve the
    # last correction on the strength of an earlier render or a low 2D residual.
    verification = 0
    if history[-1]["changed"] and not mock and any(f["players"] for f in frames):
        tag = "round_final"
        packs, checks, missing = _review_windows(
            args, source, previous, request, tag, replay=folder, prior_checks=assessment["checks"],
            final=True, **options,
        )
        targets = [p for p in packs if p["brief"].get("pose_targets")]
        if missing:
            return _pending(folder, missing)
        verification = len(targets)
        by_window = {p["window_id"]: a for p, a in zip(targets, checks, strict=True)}
        assessment = audit(packs, [by_window.get(p["window_id"], {}) for p in packs], source, mock)
        if assessment["checks"]:
            assessment["animation_sha256"] = packs[0]["animation_sha256"]
    assessment["verification_windows"] = verification
    if assessment["checks"] and assessment["animation_sha256"] != _sha(folder / "web/smplx_anim.bin"):
        raise ValueError("Current motion differs from the reviewed animation")
    _save(folder / "qa/pose_audit.json", assessment)
    print(
        f"[review] Pose assessment: {assessment['status']}, {assessment['needs_fix']} need edits, "
        f"{assessment['uncertain']} uncertain. See qa/pose_audit.json",
        flush=True,
    )
    (root / "pending.json").unlink(missing_ok=True)
    # Directory names must not change exported scene files for the same reviewed source.
    sequence = f"{clip['first_frame']}_{clip['last_frame']}_{config['source'][:16]}"
    with timed(folder, "final_export"):
        _export(base, folder, args, sequence_id=sequence)
    if assessment["checks"] and assessment["animation_sha256"] != _sha(folder / "web/smplx_anim.bin"):
        raise ValueError("Exported motion differs from the reviewed animation")
    with timed(folder, "final_qa"):
        selected = _qa(base, folder, previous)
        gait_summary = _gait_qa(folder, root / tag)
    mode = "mock" if mock else ("api" if request is not None else "chat")
    target = args.freeze_review or folder / "review_bundle"
    with timed(folder, "freeze"):
        freeze_review(base, folder, target, portable=True)
    return _complete(
        folder,
        {
            "mode": mode,
            **clip,
            "rounds": history,
            "pose_audit": _audit_summary(assessment),
            "gait_audit": gait_summary,
            "qa_frames": selected,
            "review_bundle": str(target),
            "bundle_sha256": _sha(target / "manifest.json"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--frame-start", type=int)
    parser.add_argument("--frame-end", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-glb", action="store_true")
    parser.add_argument("--export-offline-html", action="store_true")
    parser.add_argument("--render-videos", action="store_true")
    add_review_arguments(parser)
    parser.add_argument("--wait-for-replies", type=int, default=0, metavar="SECONDS",
                        help="Wait up to this many seconds per Chat batch. Default: exit when pending.")
    args = parser.parse_args()
    if args.wait_for_replies < 0:
        parser.error("--wait-for-replies must be nonnegative")
    if args.refit_review and not args.review_bundle:
        parser.error("--refit-review requires --review-bundle")
    if args.refresh_pitch and not args.review_bundle:
        parser.error("--refresh-pitch requires --review-bundle")
    if args.review_bundle:
        reproduce(args)
    elif args.review_base:
        run_review(args)
    else:
        parser.error("Provide --review-base for a new visual pass, or --review-bundle for reproduction")


if __name__ == "__main__":
    main()
