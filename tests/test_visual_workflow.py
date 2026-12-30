"""Exercise the Chat and API CLIs with real checkpoints and a tiny portable review."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from soccer_recon.calibration import pitch_texture
from soccer_recon.reconstruction import review_images
from soccer_recon.reconstruction import run_api_reconstruction as api
from soccer_recon.reconstruction import run_visual_review as review
from soccer_recon.reconstruction.visual_review import prepare_assets, read, write


@pytest.fixture
def clip(tmp_path, monkeypatch):
    """Stub expensive computation only. All commands read their state back from disk."""
    base = tmp_path / "initial"
    out = tmp_path / "output"
    for path in (base / "web/frames", base / "raw_jsons"):
        path.mkdir(parents=True)
    frames = []
    for fid in range(31, 35):
        name = f"{fid:011d}.jpg"
        pixels = np.full((120, 200, 3), fid, dtype=np.uint8)
        assert cv2.imwrite(str(base / "raw_jsons" / name), pixels)
        (base / "web/frames" / name).write_bytes((base / "raw_jsons" / name).read_bytes())
        write((base / "raw_jsons" / name).with_suffix(".json"), {})
        frames.append(
            {
                "frameId": fid,
                "time": (fid - 31) / 50,
                "image": "frames/" + name,
                "imageSize": [200, 120],
                "ballObservation": "estimated",
                "players": [],
                "xyz": [0, 0, 0.11],
            }
        )
    write(base / "web/data.json", {"frames": frames, "meta": {"fps": 50}})
    write(base / "web/motion.json", {"frames": frames})
    write(base / "web/players_appearance.json", {"actors": []})
    write(base / "web/camera.json", {})
    write(base / "vlm_plan.json", {})
    for name in ("smplx_anim.bin", "smplx_pbr_mesh.bin"):
        (base / "web" / name).write_bytes(b"initial")

    def capture(replay, cache, ids):
        for fid in ids:
            (cache / f"{fid}.jpg").write_bytes((base / f"raw_jsons/{fid:011d}.jpg").read_bytes())

    def prepare(base, cache):
        np.savez(cache / "measurements.npz", valid=[True], parents=[-1])

    def fit(base, folder, device, steps):
        np.savez(folder / "work/solution.npz", xyz=[0, 0, 0.11])
        write(folder / "qa/pose_fit.json", {"after": {"steps": steps}})

    def export(base, folder, *, sequence_id=None, **kwargs):
        prepare_assets(base, folder)
        data = read(base / "web/data.json")
        data["meta"]["sequenceId"] = sequence_id or folder.name
        write(folder / "web/data.json", data)
        for name in ("motion.json", "players_appearance.json"):
            (folder / "web" / name).write_bytes((base / "web" / name).read_bytes())
        write(folder / "reconstruct_summary.json", {"frames": len(data["frames"])})

    monkeypatch.setattr(review_images, "capture_frames", Mock(side_effect=capture))
    monkeypatch.setattr(review, "prepare", Mock(side_effect=prepare))
    monkeypatch.setattr(review, "fit", Mock(side_effect=fit))
    monkeypatch.setattr(review, "export", Mock(side_effect=export))
    monkeypatch.setattr(
        api,
        "call_multimodal_api",
        Mock(side_effect=AssertionError("Unexpected API call")),
    )
    monkeypatch.setattr(
        api,
        "run_stage_preprocess",
        Mock(side_effect=AssertionError("Unexpected inference")),
    )

    def invoke(module, *args):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
        module.main()

    def run(module=review, rounds=1, destination=out, *, actor=None):
        options = []
        if module is api:
            options = [
                "--config",
                tmp_path / "missing.yml",
                "--provider",
                "openai",
                "--model",
                "fake",
                "--api-key",
                "test-placeholder",
                "--api-concurrency",
                "1",
            ]
        if actor:
            options.extend(["--review-actor", actor])
        invoke(
            module,
            "--review-base",
            base,
            "--work-dir",
            destination,
            "--review-rounds",
            rounds,
            "--review-window",
            2,
            "--device",
            "cpu",
            *options,
        )

    return SimpleNamespace(base=base, out=out, root=out / "review_requests", run=run, invoke=invoke)


@pytest.fixture
def player_clip(clip):
    """One tracked actor in both windows, with a small readable animation buffer."""
    web = clip.base / "web"
    data = read(web / "data.json")
    for frame in data["frames"]:
        frame["camera"] = {
            "C": [0, 0, 0],
            "R": np.eye(3).tolist(),
            "K": [[100, 0, 100], [0, 100, 60], [0, 0, 1]],
        }
        frame["players"] = [
            {
                "id": "p7",
                "team": "home",
                "box": [80, 14, 120, 108],
                "joints": {"head": [0, -1, 3], "pelvis": [0, 0, 3]},
            }
        ]
    write(web / "data.json", data)
    write(web / "motion.json", {"frames": data["frames"]})
    write(web / "players_appearance.json", {"actors": [{"id": "p7", "kit": "home"}]})
    # Four frames, one actor per frame. Columns are left, up and forward.
    header = np.array([4, 4, 0, 1, 2, 3, 4], dtype="<u4").tobytes() + bytes(4)
    transforms = np.zeros((4, 22, 3, 4), dtype="<f4")
    transforms[:, :, :, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    (web / "smplx_anim.bin").write_bytes(header + transforms.tobytes())
    export = review.export.side_effect

    def render(base, folder, **options):
        export(base, folder, **options)
        transforms[:, 15, 0, 3] = 0.01
        (folder / "web/smplx_anim.bin").write_bytes(header + transforms.tobytes())

    review.export.side_effect = render
    return clip


def _verdict(folder, head="ok"):
    (target,) = read(folder / "brief.json")["pose_targets"]
    return {
        "pose_checks": [
            {
                "id": target["id"],
                "frame_id": target["frame_id"],
                "head": head,
                "torso": "ok",
                "arms": "ok",
                "legs": "ok",
                "occlusion": "ok",
                "note": f"Frames {target['start']}-{target['end']}, head {head}",
            }
        ]
    }


@pytest.mark.parametrize(
    "result,status", [("ok", "passed"), ("fix", "needs_review"), ("uncertain", "uncertain")]
)
def test_chat_requires_pose_checks_and_resumes_read_only_verification(player_clip, result, status):
    c = player_clip
    pending = c.root / "pending.json"
    c.run()
    first, second = map(Path, read(pending))
    assert (first.parent / "pose_sequence_01.jpg").is_file()
    assert [p["frame_id"] for p in read(first.parent / "brief.json")["pose_sequence"]] == [31, 32]
    write(first, {})
    with pytest.raises(ValueError, match="Missing pose_checks"):
        c.run()
    write(first, _verdict(first.parent, "fix"))
    with pytest.raises(ValueError, match="head_orientations"):
        c.run()
    review.fit.assert_not_called()
    track = {
        "id": "p7",
        "keyframes": [[31, 0, -12, 0], [32, 0, -8, 0]],
        "note": "Side profile on approach.",
    }
    write(first, {**_verdict(first.parent, "fix"), "pose_review": {"head_orientations": [track]}})
    write(second, _verdict(second.parent))
    c.run()
    final_a, final_b = map(Path, read(pending))
    assert final_a.parent.parent == final_b.parent.parent == c.root / "round_final"
    assert review_images.capture_frames.call_args.args[0] == c.out
    assert read(c.root / "round_01/audit.json")["needs_fix"] == 1
    assert (
        read(c.out / "pose_review/review.json")["head_orientations"][0]["keyframes"] == track["keyframes"]
    )
    write(final_a, {**_verdict(final_a.parent), "detail_frames": [31]})
    with pytest.raises(ValueError, match="Final verification accepts only pose_checks"):
        c.run()
    write(final_a, _verdict(final_a.parent, result))
    c.run()
    assert read(pending) == [str(final_b)]
    assert not (c.out / "prediction_lock.sha256").exists()
    assert review_images.capture_frames.call_count == 2
    write(final_b, _verdict(final_b.parent))
    c.run()
    review.fit.assert_called_once()
    assert not pending.exists()
    audit = read(c.out / "qa/pose_audit.json")
    assert audit["status"] == status
    assert audit["needs_fix"] == int(result == "fix")
    assert audit["uncertain"] == int(result == "uncertain")
    assert audit["presented_frames"] == audit["visible_frames"] == audit["actor_frames"] == 4
    assert audit["verification_windows"] == len(audit["checks"]) == 2
    assert (
        audit["animation_sha256"] == hashlib.sha256((c.out / "web/smplx_anim.bin").read_bytes()).hexdigest()
    )
    assert read(c.out / "review_run.json")["pose_audit"]["status"] == status
    assert read(c.out / "review_bundle/review/qa/pose_audit.json") == audit
    assert "qa/pose_audit.json" in (c.out / "prediction_lock.sha256").read_text()


@pytest.mark.parametrize("module", [review, api])
def test_review_actor_lists_keep_repeatable_flags_and_check_unknown_ids(player_clip, module):
    c = player_clip
    options = ["--provider", "mock", "--config", c.base / "missing.yml"] if module is api else []
    with pytest.raises(ValueError, match=r"Unknown original track ID for --review-actor: \['p2', 'p8'\]"):
        c.invoke(
            module, "--review-base", c.base, "--work-dir", c.out, *options,
            "--review-actor", "p8, p7, p8", "--review-actor", "p2",
        )
    assert not (c.root / "config.json").exists()


@pytest.mark.parametrize("value", ["", ",p7", "p7, ", "p2,,p7"])
def test_review_actor_rejects_empty_ids_before_processing(clip, value, capsys):
    with pytest.raises(SystemExit) as exc:
        clip.invoke(api, "--work-dir", clip.out, "--review-actor", value)
    assert exc.value.code == 2
    assert "--review-actor: Empty track ID" in capsys.readouterr().err
    assert not clip.out.exists()


def test_chat_and_api_share_gait_views_and_freeze_final_audit(player_clip, monkeypatch, tmp_path):
    from soccer_recon.reconstruction import review_gait, review_multiview

    c = player_clip
    cmd = (
        review,
        "--review-base",
        c.base,
        "--work-dir",
        c.out,
        "--device",
        "cpu",
        "--review-rounds",
        1,
        "--review-window",
        2,
        "--review-actor",
        "p7",
    )
    span = {"id": "p7", "start": 31, "end": 32}
    alert = dict(**span, frame_id=31, kind="foot_slide", severity=2, reason="Check support")

    def report(web, *, mesh):
        assert mesh
        alerts = [alert] if web == c.base / "web" else []
        return {
            "summary": {"actor_frames": 4, "straight_run": 2},
            "alerts": alerts,
            "runs": [span],
            "warnings": [],
        }

    def render(replay, output, jobs):
        output.mkdir(parents=True, exist_ok=True)
        views = {name: output / f"{name}.jpg" for name in ("side", "rear")}
        for path, value in zip(views.values(), (100, 180), strict=True):
            assert cv2.imwrite(str(path), np.full((164, 164, 3), value, dtype=np.uint8))
        return [dict(**job, **views) for job in jobs]

    monkeypatch.setattr(review_gait, "gait_report", Mock(side_effect=report))
    monkeypatch.setattr(review_multiview, "render_multiview", Mock(side_effect=render))
    pending = c.root / "pending.json"
    c.invoke(*cmd[:-1], "p7, p7")
    assert read(c.root / "config.json")["review_actors"] == ["p7"]
    first, second = map(Path, read(pending))
    assert read(first.parent / "brief.json")["gait_alerts"] == [alert]
    # Only --review-actor requests the second window, which has neither alerts nor runs.
    for path, frames in ((first, [31, 32]), (second, [33, 34])):
        page = path.parent / "gait_sequence_01.jpg"
        assert cv2.imread(str(page)) is not None
        assert read(path.parent / "brief.json")["gait_views"] == [
            {"id": "p7", "frame_id": t, "page": page.name} for t in frames
        ]
    reply = _verdict(first.parent)
    reply["pose_checks"][0]["legs"] = "fix"
    stride = dict(**span, mode="stride", note="Straight run in frames 31-32.")
    write(first, {**reply, "pose_review": {"gait": [stride]}})
    c.invoke(*cmd)
    assert read(pending) == [str(second)]
    review_gait.gait_report.assert_called_once()
    review_multiview.render_multiview.assert_called_once()
    write(second, _verdict(second.parent))
    c.invoke(*cmd)
    assert read(c.out / "pose_review/review.json")["gait"] == [stride]
    for path in map(Path, read(pending)):
        write(path, _verdict(path.parent))
    c.invoke(*cmd)

    audit = c.out / "qa/gait_audit.json"
    final = read(audit)
    assert final == read(c.root / "round_final/gait_audit.json")
    assert final["alerts"] == [] and final["coverage"]["five_view_samples"] == 4
    assert final["coverage"]["requested_samples"] == 4
    assert not final["coverage"]["missing_requested_views"]
    assert final["reviewed_intervals"] == [stride]
    assert (
        final["animation_sha256"] == hashlib.sha256((c.out / "web/smplx_anim.bin").read_bytes()).hexdigest()
    )
    bundle = c.out / "review_bundle"
    assert read(bundle / "review/qa/gait_audit.json") == final
    assert read(bundle / "review/review_requests/round_01/gait_audit.json")["alerts"] == [alert]
    restored = tmp_path / "frozen"
    c.invoke(
        review,
        "--review-bundle",
        bundle,
        "--work-dir",
        restored,
        "--images-dir",
        c.base / "raw_jsons",
    )
    lock = f"{hashlib.sha256(audit.read_bytes()).hexdigest()}  qa/gait_audit.json"
    for folder in (c.out, restored):
        assert read(folder / "web/qa/gait_audit.json") == read(folder / "qa/gait_audit.json") == final
        assert lock in (folder / "prediction_lock.sha256").read_text().splitlines()
    assert review_gait.gait_report.call_count == review_multiview.render_multiview.call_count == 2
    review.fit.assert_called_once()

    # Send the exact same review through the headless client, including final verification.
    def respond(*, image_paths, system_prompt, user_text, **kwargs):
        folder = image_paths[0][0].parent
        saved = c.root / folder.parent.name / folder.name
        assert system_prompt == (saved / "system.txt").read_text(encoding="utf-8")
        assert user_text == (saved / "prompt.txt").read_text(encoding="utf-8")
        assert {"pose_sequence_01.jpg", "gait_sequence_01.jpg"} <= {p.name for p, _ in image_paths}
        for image, _ in image_paths:
            assert image.read_bytes() == (saved / image.name).read_bytes()
        return (saved / "reply.json").read_text(encoding="utf-8"), {}

    api.call_multimodal_api.side_effect = respond
    automatic = tmp_path / "api"
    c.run(api, destination=automatic, actor="p7")
    assert api.call_multimodal_api.call_count == 4
    assert read(automatic / "pose_review/review.json")["gait"] == [stride]
    assert read(automatic / "review_bundle/review/qa/gait_audit.json") == final


@pytest.mark.parametrize("module", [review, api])
def test_invalid_review_actor_rejected_before_rendering(player_clip, module):
    with pytest.raises(ValueError, match="Unknown original track"):
        player_clip.run(module, actor="unknown")
    review_images.capture_frames.assert_not_called()
    api.call_multimodal_api.assert_not_called()


def test_api_rejects_actor_selection_without_a_visual_pass(clip, capsys):
    with pytest.raises(SystemExit):
        clip.invoke(api, "--work-dir", clip.out, "--review-actor", "p7")
    assert "--review-actor requires" in capsys.readouterr().err
    api.run_stage_preprocess.assert_not_called()


@pytest.mark.parametrize("module", [review, api])
def test_no_new_actor_selection_for_frozen_exports(clip, module):
    with pytest.raises(ValueError, match="--review-actor"):
        clip.invoke(module, "--work-dir", clip.out, "--review-actor", "p7", "--review-bundle", clip.base)


def test_api_rejects_repeated_missing_pose_checks_without_caching(player_clip):
    request = api.call_multimodal_api
    request.side_effect = [("{}", {}), ('{"pose_checks":[]}', {})]
    with pytest.raises(ValueError, match="Missing pose_checks"):
        player_clip.run(api)
    assert request.call_count == 2
    assert not (player_clip.root / "round_01/window_0001/reply.json").exists()
    assert not (player_clip.out / "prediction_lock.sha256").exists()
    review.fit.assert_not_called()


def test_api_retries_missing_pose_checks_and_resumes_interrupted_final_window(player_clip):
    c = player_clip
    request = api.call_multimodal_api

    def respond(*, image_paths, **kwargs):
        folder = image_paths[0][0].parent
        assert image_paths[-1][0].name == "pose_sequence_01.jpg"
        if request.call_count == 1:
            return "{}", {}
        if folder.parent.name == "round_final" and folder.name == "window_0002" and request.call_count == 5:
            raise TimeoutError("final interrupted")
        return json.dumps(_verdict(folder)), {}

    request.side_effect = respond
    with pytest.raises(TimeoutError, match="final interrupted"):
        c.run(api)
    assert "Missing pose_checks" in request.call_args_list[1].kwargs["user_text"]
    assert (
        request.call_args_list[1].kwargs["image_paths"] == request.call_args_list[0].kwargs["image_paths"]
    )
    final = c.root / "round_final"
    assert set(read(final / "window_0001/reply.json")) == {"pose_checks"}
    assert not (final / "window_0002/reply.json").exists()
    assert not (c.out / "prediction_lock.sha256").exists()
    interrupted = request.call_args.kwargs
    c.run(api)
    assert request.call_count == 6 and request.call_args.kwargs == interrupted
    review.fit.assert_called_once()
    usage = read(c.out / "api_usage.json")
    assert usage["visual_review"]["pose_audit"]["status"] == "passed"
    assert [r["request"] for r in usage["api_calls"]][-2:] == [
        "round_final/window_0001/1",
        "round_final/window_0002/1",
    ]


@pytest.mark.parametrize("when", ["resume", "export"])
def test_chat_rejects_motion_different_from_the_reviewed_render(player_clip, when):
    c = player_clip
    for _ in range(2):
        c.run()
        for path in map(Path, read(c.root / "pending.json")):
            write(path, _verdict(path.parent))
    animation = c.out / "web/smplx_anim.bin"
    if when == "resume":
        animation.write_bytes(b"changed after capture")
        message = "Animation changed after visual capture"
    else:
        render = review.export.side_effect

        def changed_export(base, folder, **options):
            render(base, folder, **options)
            animation.write_bytes(b"changed during export")

        review.export.side_effect = changed_export
        message = "Exported motion differs from the reviewed animation"
    with pytest.raises(ValueError, match=message):
        c.run()
    review.fit.assert_called_once()
    assert not (c.out / "prediction_lock.sha256").exists()
    assert not (c.out / "review_bundle").exists()


@pytest.mark.parametrize("module", [review, api])
def test_stable_player_fit_uses_latest_verdict_without_an_extra_call(player_clip, module):
    c = player_clip

    def answer(folder):
        return _verdict(folder, "uncertain" if folder.parent.name == "round_02" else "ok")

    if module is api:
        api.call_multimodal_api.side_effect = lambda **kw: (
            json.dumps(answer(kw["image_paths"][0][0].parent)),
            {},
        )
        c.run(api, rounds=3)
        assert api.call_multimodal_api.call_count == 4
    else:
        for _ in range(2):
            c.run(rounds=3)
            for path in map(Path, read(c.root / "pending.json")):
                write(path, answer(path.parent))
        c.run(rounds=3)
    result = read(c.out / "review_run.json")
    assert [r["changed"] for r in result["rounds"]] == [True, False]
    assert result["pose_audit"]["verification_windows"] == 0
    assert result["pose_audit"]["status"] == "uncertain"
    assert result["pose_audit"]["uncertain"] == 2
    assert not (c.root / "round_final").exists()
    assert not (c.root / "round_03").exists()
    review.fit.assert_called_once()


def test_chat_resumes_partial_windows_details_and_finished_round(clip):
    pending = clip.root / "pending.json"
    clip.run(rounds=3)
    first, second = map(Path, read(pending))
    assert first.with_name("system.txt").is_file()
    assert first.with_name("prompt.txt").is_file()
    write(first, {"detail_frames": [32]})
    clip.run(rounds=3)
    assert read(pending) == [str(second)]
    review_images.capture_frames.assert_called_once()
    write(second, {})
    clip.run(rounds=3)
    (detail,) = map(Path, read(pending))
    assert read(detail.with_name("brief.json"))["sampled_frames"] == [32]
    review.fit.assert_not_called()
    centres = [[32, 99, 56]]
    write(detail, {"evidence": {"image_centres": centres}})
    clip.run(rounds=3)
    assert read(clip.root / "round_01/done.json")["responses"] == 3
    assert review_images.capture_frames.call_args.args[0] == clip.out
    next_first, next_second = map(Path, read(pending))
    prompt = next_first.with_name("prompt.txt").read_text(encoding="utf-8")
    assert json.loads(prompt.split("\n", 1)[1])["previous"]["evidence"]["image_centres"] == centres
    write(next_first, {})
    write(next_second, {})
    clip.run(rounds=3)
    result = read(clip.out / "review_run.json")
    assert result["mode"] == "chat"
    assert [row["changed"] for row in result["rounds"]] == [True, False]
    assert read(clip.out / "evidence.json")["image_centres"] == centres
    assert not pending.exists() and not (clip.root / "round_03").exists()
    assert (clip.out / "prediction_lock.sha256").is_file()
    review.prepare.assert_called_once()
    review.fit.assert_called_once()
    with pytest.raises(ValueError, match="locked"):
        clip.run(rounds=3)


def test_resume_rejects_corrupt_answer(clip):
    clip.run()
    reply = Path(read(clip.root / "pending.json")[0])
    reply.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid saved evidence"):
        clip.run()
    review.fit.assert_not_called()
    assert not (clip.out / "prediction_lock.sha256").exists()


@pytest.mark.parametrize(
    "asset", ["web/smplx_anim.bin", "raw_jsons/00000000031.jpg", "raw_jsons/00000000034.json"]
)
def test_resume_rejects_different_mesh_source_or_native_pose(clip, asset):
    clip.run()
    (clip.base / asset).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        clip.run()
    review_images.capture_frames.assert_called_once()
    review.fit.assert_not_called()
    assert not (clip.out / "prediction_lock.sha256").exists()


def test_api_retries_invalid_json_and_reuses_validated_reply_after_outage(clip):
    request = api.call_multimodal_api
    request.side_effect = [
        ("{", {}),
        ('{"evidence":{"unresolved":[31]}}', {}),
        TimeoutError("interrupted"),
        ("{}", {}),
    ]
    with pytest.raises(TimeoutError, match="interrupted"):
        clip.run(api)
    folder = clip.root / "round_01/window_0001"
    assert (folder / "response_1.txt").read_text() == "{"
    assert read(folder / "reply.json")["evidence"]["unresolved"] == [31]
    initial, retry, failed = [call.kwargs for call in request.call_args_list]
    assert initial["user_text"] == (folder / "prompt.txt").read_text(encoding="utf-8")
    assert retry["user_text"] == (folder / "retry_prompt.txt").read_text(encoding="utf-8")
    assert retry["user_text"].startswith(initial["user_text"] + "\n")
    assert "上次输出：\n{" in retry["user_text"]
    assert len(initial["image_paths"]) == 4
    assert initial["image_paths"] == retry["image_paths"] != failed["image_paths"]
    review.fit.assert_not_called()
    clip.run(api)
    assert request.call_count == 4
    assert request.call_args.kwargs == failed
    assert read(clip.out / "evidence.json")["unresolved"] == [31]
    usage = read(clip.out / "api_usage.json")
    assert usage["visual_review"]["mode"] == "api"
    assert [call["request"] for call in usage["api_calls"]] == [
        "round_01/window_0001/1",
        "round_01/window_0001/2",
        "round_01/window_0002/1",
    ]
    review.fit.assert_called_once()


def test_api_stops_after_second_invalid_reply_without_caching_it(clip):
    api.call_multimodal_api.side_effect = [("bad json", {}), ('{"evidence":{"unresolved":[34]}}', {})]
    with pytest.raises(ValueError, match="Invalid visual review"):
        clip.run(api)
    folder = clip.root / "round_01/window_0001"
    assert (folder / "response_2.txt").exists()
    assert not (folder / "reply.json").exists()
    assert not (clip.out / "prediction_lock.sha256").exists()
    assert api.call_multimodal_api.call_count == 2
    review.fit.assert_not_called()


def test_chat_and_api_use_identical_prompts_images_and_evidence(clip, tmp_path):
    clip.run()
    answers = [{"evidence": {"image_centres": [[31, 90, 70]]}}, {"evidence": {"unresolved": [34]}}]
    replies = list(map(Path, read(clip.root / "pending.json")))
    for path, patch in zip(replies, answers, strict=True):
        write(path, patch)
    clip.run()
    alt = tmp_path / "api"
    api.call_multimodal_api.side_effect = [(json.dumps(a), {}) for a in answers]
    clip.run(api, destination=alt)
    for path, request in zip(replies, api.call_multimodal_api.call_args_list, strict=True):
        assert request.kwargs["system_prompt"] == path.with_name("system.txt").read_text(encoding="utf-8")
        assert request.kwargs["user_text"] == path.with_name("prompt.txt").read_text(encoding="utf-8")
        for image, _ in request.kwargs["image_paths"]:
            assert image.read_bytes() == path.with_name(image.name).read_bytes()
    # Chat keeps the submitted JSON. The API saves normalized JSON. Solver inputs must agree.
    for name in (
        "evidence.json",
        "team/review.json",
        "pose_review/review.json",
        "review_requests/round_01/merged.json",
    ):
        assert (clip.out / name).read_bytes() == (alt / name).read_bytes()


@pytest.mark.parametrize("target", ["base", "locked", "partial"])
def test_api_prevents_overwriting_initial_locked_or_partial_work(clip, monkeypatch, target):
    monkeypatch.setattr(api, "resolve_model_profile", Mock(side_effect=AssertionError("Model lookup")))
    output = clip.base if target == "base" else clip.out
    args = ["--review-base", clip.base]
    if target == "locked":
        output.mkdir()
        (output / "prediction_lock.sha256").touch()
    elif target == "partial":
        clip.run()
        args = ["--visual-review", "--images-dir", clip.base / "raw_jsons"]
    with pytest.raises(SystemExit) as error:
        clip.invoke(api, "--work-dir", output, *args)
    assert error.value.code == 2
    api.resolve_model_profile.assert_not_called()
    assert not (output / "api_usage.json").exists()


@pytest.mark.parametrize("refit", [False, True])
def test_api_restores_chat_bundle_without_provider_config_or_credentials(
    clip, tmp_path, monkeypatch, refit
):
    clip.run()
    for path in read(clip.root / "pending.json"):
        write(Path(path), {})
    clip.run()
    review.fit.reset_mock()
    review.prepare.reset_mock()
    for name in ("resolve_model_profile", "load_api_config_file", "_expand_env_value"):
        monkeypatch.setattr(api, name, Mock(side_effect=AssertionError(f"Unexpected {name}")))
    restored = tmp_path / "restored"
    clip.invoke(
        api,
        "--review-bundle",
        clip.out / "review_bundle",
        "--work-dir",
        restored,
        "--config",
        tmp_path / "missing.yml",
        "--profile",
        "unconfigured",
        "--images-dir",
        clip.base / "raw_jsons",
        "--device",
        "cpu",
        *(["--refit-review"] if refit else []),
    )
    usage = read(restored / "api_usage.json")
    report = usage["visual_review"]
    assert usage["api_calls"] == []
    assert report["mode"] == ("refit" if refit else "frozen")
    if refit:
        assert "pose_audit" not in report
        assert not (restored / "qa/pose_audit.json").exists()
        assert (restored / "qa/prior/pose_audit.json").is_file()
        assert (restored / "qa/prior/qa_verify.jpg").is_file()
        assert not (restored / "web/qa/qa_verify.jpg").exists()
    else:
        assert report["pose_audit"] == read(clip.out / "review_run.json")["pose_audit"]
        assert (restored / "web/qa/qa_verify.jpg").is_file()
    assert report["model_calls"] == 0
    assert report["fps"] == 50 and report["source_frames"] == 4
    assert report["checked_files"]["web/data.json"] and not report["different_files"]
    assert (restored / "prediction_lock.sha256").is_file()
    assert review.fit.call_count == review.prepare.call_count == int(refit)
    api.call_multimodal_api.assert_not_called()
    api.run_stage_preprocess.assert_not_called()


def test_refit_recovers_recorded_settings_and_review_history(clip, tmp_path):
    cmd = (review, "--review-base", clip.base, "--work-dir", clip.out, "--review-steps", 17)
    for _ in range(2):
        clip.invoke(*cmd)
        for path in read(clip.root / "pending.json"):
            write(Path(path), {})
    clip.invoke(*cmd)
    restored = tmp_path / "refit"
    clip.invoke(
        review,
        "--review-bundle",
        clip.out / "review_bundle",
        "--images-dir",
        clip.base / "raw_jsons",
        "--work-dir",
        restored,
        "--refit-review",
    )
    assert review.fit.call_args.args[-1] == read(restored / "review_run.json")["steps"] == 17
    for name in ("prompt.txt", "system.txt", "reply.json"):
        path = Path("review_requests/round_02/window_0001") / name
        assert (restored / path).read_bytes() == (clip.out / path).read_bytes()


@pytest.fixture
def legacy_bundle(clip, tmp_path):
    clip.run()
    for path in read(clip.root / "pending.json"):
        write(Path(path), {})
    clip.run()
    review.prepare.reset_mock()
    review.fit.reset_mock()

    # Older solves could carry textures in both the initial and the reviewed assets.
    data = read(clip.base / "web/data.json")
    data["meta"].update(hasAdBoardsFar=True, hasAdBoardsNear=True)
    write(clip.base / "web/data.json", data)
    (clip.base / "web/ad_boards_far.jpg").write_bytes(b"far")
    (clip.base / "web/pitch_rgb.jpg").write_bytes(b"old turf")
    (clip.out / "team/ad_boards_near.jpg").write_bytes(b"near")
    (clip.out / "team/pitch_rgb.jpg").write_bytes(b"old override")
    review.export(clip.base, clip.out, sequence_id="legacy")
    return review.freeze_review(clip.base, clip.out, tmp_path / "legacy", portable=True)


def test_legacy_bundle_replays_without_implicit_refresh(clip, legacy_bundle, tmp_path):
    restored = tmp_path / "legacy_replay"
    clip.invoke(
        review,
        "--review-bundle",
        legacy_bundle,
        "--review-base",
        clip.base,
        "--work-dir",
        restored,
    )
    assert review.export.call_args.kwargs["legacy_boards"]
    assert read(restored / "review_run.json")["checked_files"]["web/data.json"]
    assert (restored / "web/pitch_rgb.jpg").read_bytes() == b"old override"
    review.fit.assert_not_called()


@pytest.fixture
def clean_turf(monkeypatch):
    def rebuild(base, web, frames):
        assert frames == read(base / "web/data.json")["frames"]
        (web / "pitch_rgb.jpg").write_bytes(b"clean turf")
        return {"version": pitch_texture.VERSION}

    monkeypatch.setattr(pitch_texture, "rebuild_from_records", Mock(side_effect=rebuild))


def test_refitting_legacy_bundle_also_removes_boards(clip, legacy_bundle, tmp_path, clean_turf):
    updated = tmp_path / "new_fit"
    clip.invoke(
        review,
        "--review-bundle",
        legacy_bundle,
        "--review-base",
        clip.base,
        "--work-dir",
        updated,
        "--refit-review",
    )
    review.fit.assert_called_once()
    assert not review.export.call_args.kwargs["legacy_boards"]
    assert not list(updated.rglob("ad_boards_*.jpg"))
    assert (updated / "web/pitch_rgb.jpg").read_bytes() == b"clean turf"
    assert read(updated / "review_run.json")["mode"] == "refit"


def test_refresh_pitch_preserves_frozen_fit_and_exports_replayable_bundle(
    clip, legacy_bundle, tmp_path, clean_turf
):
    updated = tmp_path / "clean"
    before = {
        p: p.read_bytes() for root in (clip.base, legacy_bundle) for p in root.rglob("*") if p.is_file()
    }
    clip.invoke(
        review,
        "--review-bundle",
        legacy_bundle,
        "--review-base",
        clip.base,
        "--work-dir",
        updated,
        "--refresh-pitch",
    )
    assert all(path.read_bytes() == contents for path, contents in before.items())
    data = read(updated / "web/data.json")
    assert data["frames"] == read(clip.out / "web/data.json")["frames"]
    assert data["meta"]["pitchTextureVersion"] == pitch_texture.VERSION
    assert not {"hasAdBoardsFar", "hasAdBoardsNear"}.intersection(data["meta"])
    assert not list(updated.rglob("ad_boards_*.jpg"))
    assert (updated / "web/pitch_rgb.jpg").read_bytes() == b"clean turf"
    result = read(updated / "review_run.json")
    assert result["mode"] == "pitch_refresh" and not result["different_files"]
    assert "web/data.json" not in result["checked_files"]
    assert result["checked_files"]["web/motion.json"]

    restored = tmp_path / "replayed"
    clip.invoke(
        api,
        "--review-bundle",
        updated / "review_bundle",
        "--images-dir",
        clip.base / "raw_jsons",
        "--work-dir",
        restored,
    )
    report = read(restored / "review_run.json")
    assert report["mode"] == "frozen" and not report["different_files"]
    assert report["checked_files"]["web/pitch_rgb.jpg"]
    assert report["checked_files"]["web/data.json"]
    assert (restored / "work/solution.npz").read_bytes() == (clip.out / "work/solution.npz").read_bytes()
    pitch_texture.rebuild_from_records.assert_called_once()
    review.prepare.assert_not_called()
    review.fit.assert_not_called()
    api.call_multimodal_api.assert_not_called()
    api.run_stage_preprocess.assert_not_called()


@pytest.mark.parametrize("module", [review, api])
def test_pitch_refresh_requires_a_frozen_bundle(clip, legacy_bundle, tmp_path, module):
    dest = tmp_path / "invalid"
    args = [module, "--work-dir", dest, "--refresh-pitch"]
    with pytest.raises(SystemExit) as error:
        clip.invoke(*args, "--review-base", clip.base)
    assert error.value.code == 2
    with pytest.raises(ValueError, match="--refit-review"):
        clip.invoke(*args, "--review-bundle", legacy_bundle, "--refit-review")
    assert not dest.exists()


def test_api_retries_cross_window_merge_conflict_before_caching(clip):
    request = api.call_multimodal_api
    request.side_effect = [
        (json.dumps({"flights": [{"contacts": [31, 34]}]}), {}),
        (json.dumps({"evidence": {"cuts": [33]}}), {}),
        (json.dumps({"remove": {"flights": [[31, 34]]}, "evidence": {"cuts": [33]}}), {}),
    ]
    clip.run(api)
    assert request.call_count == 3
    assert "Flight cannot span a camera cut" in request.call_args_list[2].kwargs["user_text"]
    assert read(clip.out / "evidence.json")["cuts"] == [33]
    review.fit.assert_called_once()


def test_responses_api_retries_429_and_incomplete_sse_stream(monkeypatch):
    class FakeResp:
        def __init__(self, status_code, lines=(), ctype="text/event-stream"):
            self.status_code = status_code
            self.headers = {"content-type": ctype}
            self._lines = [x.encode("utf-8") for x in lines]
            self.text = "rate limited"

        def iter_lines(self, decode_unicode=False):
            yield from self._lines

        def close(self):
            pass

    calls = iter(
        [
            FakeResp(429),
            FakeResp(200, [": keep-alive", 'data: {"type":"response.output_text.delta","delta":"{\\"a\\":"}']),
            FakeResp(
                200,
                [
                    ": keep-alive",
                    'data: {"type":"response.output_text.delta","delta":"{\\"ok\\":true}"}',
                    'data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}}}',
                ],
            ),
        ]
    )
    monkeypatch.setattr(api.requests, "post", lambda *a, **kw: next(calls))
    monkeypatch.setattr(api.time, "sleep", lambda _s: None)
    text, meta = api.call_multimodal_api(
        provider="openai",
        api_mode="responses",
        model="fake",
        system_prompt="sys",
        user_text="Return JSON.",
        image_paths=[],
        api_key="test-key",
        stream=True,
    )
    assert json.loads(text) == {"ok": True}
    assert meta["total_tokens"] == 15


def test_api_parallel_visual_review_handles_cross_window_conflict_and_detail_tiers(clip):
    request = api.call_multimodal_api
    seen_details = []

    def respond(*, image_paths, user_text, **kwargs):
        seen_details.append({p.name: d for p, d in image_paths})
        folder = image_paths[0][0].parent
        if folder.name == "window_0001":
            return json.dumps({"flights": [{"contacts": [31, 34]}]}), {}
        if "Flight cannot span a camera cut" in user_text:
            return json.dumps({"remove": {"flights": [[31, 34]]}, "evidence": {"cuts": [33]}}), {}
        return json.dumps({"evidence": {"cuts": [33]}}), {}

    request.side_effect = respond
    clip.invoke(
        api,
        "--review-base",
        clip.base,
        "--work-dir",
        clip.out,
        "--review-rounds",
        1,
        "--review-window",
        2,
        "--device",
        "cpu",
        "--config",
        clip.base / "missing.yml",
        "--provider",
        "openai",
        "--model",
        "fake",
        "--api-key",
        "test-placeholder",
        "--overview-detail",
        "low",
        "--zoom-detail",
        "high",
        "--api-concurrency",
        "2",
    )
    assert request.call_count == 3
    assert read(clip.out / "evidence.json")["cuts"] == [33]
    assert all(d["comparison.jpg"] == "low" and d["actors.jpg"] == "low" for d in seen_details)
    assert all(d["pose.jpg"] == "high" and d["ball.jpg"] == "high" for d in seen_details)
    review.fit.assert_called_once()


def test_joint_fit_preserves_evidence_notes_without_extra_fit(player_clip):
    c = player_clip
    c.run(rounds=2)
    for path in map(Path, read(c.root / "pending.json")):
        ready = read(path.with_name("ready.json"))
        assert ready["images"][:4] == ["comparison.jpg", "pose.jpg", "ball.jpg", "actors.jpg"]
        assert set(ready["images"]) == {p.name for p in path.parent.glob("*.jpg")}
        assert review.JOINT_PROMPT in path.with_name("system.txt").read_text()
        write(path, _verdict(path.parent))
    c.run(rounds=2)
    for path in map(Path, read(c.root / "pending.json")):
        write(path, {**_verdict(path.parent, "uncertain"), "evidence": {"notes": ["Occluded face."]}})
    c.run(rounds=2)
    assert read(c.out / "evidence.json")["notes"] == ["Occluded face."]
    assert read(c.out / "qa/pose_audit.json")["status"] == "uncertain"
    assert not (c.root / "round_final").exists()
    review.fit.assert_called_once()


def test_chat_wait_for_replies_continues_through_final_verification(player_clip, monkeypatch):
    c = player_clip
    seen = []

    def respond(_seconds):
        for reply in map(Path, read(c.root / "pending.json")):
            seen.append(reply.parent.parent.name)
            review._save(reply, _verdict(reply.parent, "uncertain"))

    monkeypatch.setattr(review.time, "sleep", respond)
    c.invoke(review, "--review-base", c.base, "--work-dir", c.out, "--device", "cpu",
             "--review-rounds", 1, "--review-window", 2, "--wait-for-replies", 5)
    assert seen == ["round_01", "round_01", "round_final", "round_final"]
    review.fit.assert_called_once()
    assert read(c.out / "review_run.json")["pose_audit"]["status"] == "uncertain"
    assert not (c.root / "pending.json").exists()
    assert (c.out / "prediction_lock.sha256").exists()


def test_parallel_review_dispatches_before_last_page_and_merges_in_order(clip, monkeypatch):
    import threading

    c = clip
    started = threading.Event()
    make_pack = review_images.make_review_pack

    def pages(*args, **kwargs):
        publish = kwargs.pop("on_window", None)
        packs = make_pack(*args, **kwargs)
        if publish:
            # Exercise reverse completion without relying on scheduler timing.
            publish(packs[1])
            assert started.wait(5), "API submission waited for all review pages"
            publish(packs[0])
        return packs

    def respond(*, image_paths, **kwargs):
        name = image_paths[0][0].parent.name
        if name == "window_0002":
            started.set()
        return json.dumps({"evidence": {"notes": [name]}}), {}

    monkeypatch.setattr(review_images, "make_review_pack", pages)
    api.call_multimodal_api.side_effect = respond
    c.invoke(api, "--review-base", c.base, "--work-dir", c.out, "--device", "cpu",
             "--review-window", 2, "--review-rounds", 1, "--api-concurrency", 2,
             "--config", c.base / "none.yaml", "--provider", "openai", "--model", "fake")
    assert read(c.out / "evidence.json")["notes"] == ["window_0001", "window_0002"]
    assert api.call_multimodal_api.call_count == 2


def test_review_reports_timings_without_counting_concurrent_intervals_twice(clip):
    from soccer_recon.reconstruction.latency import api_floor, summarize

    events = [
        dict(stage="pages", start=1.0, elapsed_s=10, completed=True),
        dict(stage="api", start=5.0, elapsed_s=3, completed=True),
        dict(stage="api", start=9.0, elapsed_s=4, completed=True),
        dict(stage="api", start=20.0, elapsed_s=2, completed=False),
    ]
    report = summarize(events[::-1])
    assert report["wall_s"] == 21 and report["measured_union_s"] == 14
    assert report["unmeasured_gaps_s"] == 7
    assert report["stage_s_including_overlap"] == {"pages": 10, "api": 9}
    assert report["failed_intervals"] == ["api"]
    assert api_floor([
        dict(stage="plan_chunk_01", elapsed_s=20), dict(stage="plan_chunk_02", elapsed_s=16),
        dict(stage="visual_review", request="round_01/window_0010/1", elapsed_s=17),
        dict(stage="visual_review", request="round_01/window_0002/2", elapsed_s=13),
        dict(stage="visual_review", request="round_final/window_0002/1", elapsed_s=10),
    ])["model_lower_bound_s"] == 47


def test_interrupted_stream_never_reuses_replies_on_changed_motion(player_clip, monkeypatch):
    c = player_clip
    make_pack = review_images.make_review_pack

    def stop_after_capture(*args, **kwargs):
        make_pack(*args, **kwargs)
        raise RuntimeError("Interrupted before index commit")

    # An interruption after a window is available can leave a valid reply but no round index.
    monkeypatch.setattr(review_images, "make_review_pack", stop_after_capture)
    with pytest.raises(RuntimeError, match="Interrupted"):
        c.run()
    first = c.root / "round_01/window_0001"
    assert (first / "ready.json").is_file()
    write(first / "reply.json", _verdict(first))
    assert not (first.parent / "windows.json").exists()
    progress = first.parent / "capture.json"
    write(progress, {**read(progress), "animation_sha256": "other"})
    with pytest.raises(ValueError, match="changed during capture"):
        c.run()
    review.fit.assert_not_called()


def test_resume_version_three_keeps_previous_prompts_and_replies(player_clip):
    c = player_clip
    c.run()
    checkpoint = c.root / "config.json"
    assert read(checkpoint)["pose_review_version"] == 4
    # Model the previous public release, which had neither joint instructions
    # nor ready markers. Both the images and saved Chat answers must be reused.
    write(checkpoint, {**read(checkpoint), "pose_review_version": 3})
    first, second = map(Path, read(c.root / "pending.json"))
    for reply in (first, second):
        system = reply.with_name("system.txt")
        prompt = system.read_text(encoding="utf-8")
        assert prompt.endswith(review.JOINT_PROMPT)
        system.write_text(prompt.removesuffix(review.JOINT_PROMPT), encoding="utf-8")
        reply.with_name("ready.json").unlink()
    write(first, _verdict(first.parent))
    c.run()
    assert read(c.root / "pending.json") == [str(second)]
    assert second.with_name("ready.json").is_file()
    review_images.capture_frames.assert_called_once()
    write(second, _verdict(second.parent))
    c.run()
    for reply in map(Path, read(c.root / "pending.json")):
        assert reply.parent.parent.name == "round_final"
        write(reply, _verdict(reply.parent))
    c.run()
    assert read(checkpoint)["pose_review_version"] == 3
    assert read(c.out / "qa/pose_audit.json")["status"] == "passed"
    review.fit.assert_called_once()
