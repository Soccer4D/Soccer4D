"""Per-player verdicts and correction evidence for source-aligned review."""

from copy import deepcopy

import pytest

from soccer_recon.reconstruction.review_actions import (
    PARTS,
    add_targets,
    audit,
    checked_reply,
    pose_focus,
)
from soccer_recon.reconstruction.visual_review import write


@pytest.fixture
def scene():
    source = {
        "meta": {"fps": 25},
        "frames": [
            {
                "frameId": t,
                "shotId": int(t >= 47),
                "imageSize": [160, 90],
                "players": [{"id": "p8", "box": [20, 5, 55, 80]}, {"id": "p5", "box": [115, 20, 140, 65]}],
            }
            for t in range(42, 49)
        ],
    }
    ids = list(range(42, 47))
    brief = {"pose_sequence": [{"frame_id": t, "id": "p8"} for t in ids]}
    pack = {"brief": brief, "frame_ids": ids}
    add_targets(pack, {(44, "p8"): ["接球"]})
    check = {"id": "p8", "frame_id": 44, **dict.fromkeys(PARTS, "ok"), "note": "44 抬头，左脚支撑"}
    return source, pack, check


def test_focus_keeps_the_shot_boundary_and_follows_the_saving_keeper(tmp_path, scene):
    source, _, _ = scene
    source["frames"][3]["visualUv"] = [56, 66]
    source["frames"][-1]["players"][1]["team"] = "gk_away"
    source["frames"][-1]["visualUv"] = [118, 63]
    (tmp_path / "web").mkdir()
    write(tmp_path / "web/data.json", source)
    write(tmp_path / "vlm_plan.json", {"kick_frames": [{"frame_id": 45}]})
    focus, events = pose_focus(tmp_path, tmp_path, None)
    assert focus == {t: ["p8"] if t < 47 else ["p5"] for t in range(42, 49)}
    assert "扑救" in events[48, "p5"][0]
    assert "触球" in events[45, "p8"][0]


def test_gait_edits_trigger_review_including_neighbours_but_not_across_cut(tmp_path, scene):
    source, _, _ = scene
    (tmp_path / "web").mkdir()
    write(tmp_path / "web/data.json", source)
    write(tmp_path / "vlm_plan.json", {})
    gait = {"id": "p8", "mode": "stride", "start": 44, "end": 46, "note": "沿边线直跑"}
    focus, events = pose_focus(tmp_path, tmp_path, {"pose_review": {"gait": [gait]}})
    assert focus == {t: ["p8"] for t in range(43, 47)}
    assert all("复查步态" in events[t, "p8"] for t in range(44, 47))


def test_same_actor_needs_a_new_verdict_after_a_cut(scene):
    source, pack, check = scene
    pack["brief"]["cuts"] = [47]
    pack["brief"]["pose_sequence"].extend([{"frame_id": t, "id": "p8"} for t in [47, 48]])
    pack["frame_ids"].extend([47, 48])
    add_targets(pack, {})
    with pytest.raises(ValueError, match="Missing pose_checks"):
        checked_reply({"pose_checks": [check]}, pack, source)
    second = {**check, "frame_id": 48, "head": "uncertain"}
    response = checked_reply({"pose_checks": [check, second]}, pack, source)
    report = audit([pack], [response], source, False)
    assert report["status"] == "uncertain"
    assert (report["visible_frames"], report["actor_frames"], report["uncertain"]) == (7, 7, 1)
    assert audit([pack], [{}], source, True)["status"] == "not_reviewed"
    pack["brief"]["unshown_targets"] = [[47, "p5"]]
    assert audit([pack], [response], source, False)["status"] == "needs_review"


@pytest.mark.parametrize(
    "field,value", [("id", "p5"), ("frame_id", True), ("arms", "unsure"), ("note", "  ")]
)
def test_rejects_missing_or_invalid_verdict_fields(scene, field, value):
    source, pack, check = scene
    with pytest.raises(ValueError):
        checked_reply({"pose_checks": [{**check, field: value}]}, pack, source)


def test_action_corrections_are_specific_to_actor_body_part_and_prior(scene):
    source, pack, check = scene
    head = {"id": "p8", "keyframes": [[42, 10, 4, 0], [46, 22, 5, 0]], "note": "下巴微抬"}
    raw = {
        "pose_checks": [{**check, "head": "fix", "legs": "fix"}],
        "pose_review": {"head_orientations": [head]},
    }
    with pytest.raises(ValueError, match="legs"):
        checked_reply(raw, pack, source)
    raw["pose_review"]["annotations"] = [{"frame_id": 44, "id": "p8", "joints": {"head": [30, 10]}}]
    with pytest.raises(ValueError, match="legs"):
        checked_reply(raw, pack, source)
    raw["pose_review"]["annotations"][0]["joints"] = {"leftAnkle": [32, 74]}
    before = deepcopy(raw)
    checked_reply(raw, pack, source)
    assert raw == before
    with pytest.raises(ValueError, match="Missing correction"):
        checked_reply(raw, pack, source, previous=before)
    undo = {
        "pose_checks": raw["pose_checks"],
        "remove": {"head_orientations": [[42, 46, "p8"]], "annotations": [[44, "p8"]]},
    }
    with pytest.raises(ValueError, match="Missing correction"):
        checked_reply(undo, pack, source)
    checked_reply(undo, pack, source, previous=before)


@pytest.mark.parametrize(
    "mode,parts",
    [
        ("plant", ["legs"]),
        ("swing", ["legs"]),
        ("stride", ["legs"]),
        ("free_arms", ["arms"]),
        ("free", ["legs", "arms"]),
    ],
)
def test_gait_fixes_require_matching_change_and_body_part(scene, mode, parts):
    source, pack, check = scene
    interval = {
        "id": "p8",
        "mode": mode,
        "start": 43,
        "end": 45,
        "note": "43–45 双臂外展，左鞋低",
    }
    key = [43, 45, "p8", mode]
    if mode in ("plant", "swing"):
        interval["side"] = "left"
        key.append("left")
    verdict = {**check, **dict.fromkeys(parts, "fix")}
    raw = {"pose_checks": [verdict], "pose_review": {"gait": [interval]}}
    checked_reply(raw, pack, source)
    for part in set(PARTS) - set(parts):
        with pytest.raises(ValueError, match=part):
            checked_reply({**raw, "pose_checks": [{**verdict, part: "fix"}]}, pack, source)
    undo = {"pose_checks": [verdict], "remove": {"gait": [key]}}
    checked_reply(undo, pack, source, previous=raw)
    with pytest.raises(ValueError, match="Missing correction"):
        checked_reply(undo, pack, source)
    for edits in (
        [dict(interval, note="仅改说明")],
        [dict(interval, end=44), dict(interval, start=45)],
    ):
        with pytest.raises(ValueError, match="Missing correction"):
            checked_reply({**undo, "pose_review": {"gait": edits}}, pack, source, previous=raw)
    with pytest.raises(ValueError, match="Final verification"):
        checked_reply(raw, pack, source, final=True)


def test_gait_fix_does_not_cover_other_players_or_shots(scene):
    source, pack, check = scene
    pack["frame_ids"].extend([47, 48])
    pack["brief"]["sampled_frames"] = pack["frame_ids"]
    for name, start in [("p5", 42), ("p8", 47)]:
        row = {
            "id": name,
            "start": start,
            "end": start + 1,
            "mode": "stride",
            "note": "连续直跑",
        }
        response = {
            "pose_checks": [{**check, "legs": "fix"}],
            "pose_review": {"gait": [row]},
        }
        with pytest.raises(ValueError, match="legs"):
            checked_reply(response, pack, source)


def test_detail_request_must_cover_action_and_cannot_repeat(scene):
    source, pack, check = scene
    raw = {"pose_checks": [{**check, "arms": "fix"}], "detail_frames": [47]}
    with pytest.raises(ValueError, match="arms"):
        checked_reply(raw, pack, source)
    raw["detail_frames"] = [44]
    checked_reply(raw, pack, source)
    with pytest.raises(ValueError, match="detail_frames"):
        checked_reply(raw, pack, source, detail=True)
    detail = checked_reply({"pose_checks": [{**check, "arms": "uncertain"}]}, pack, source, detail=True)
    source["frames"] = source["frames"][:5]
    first = checked_reply({"pose_checks": [check]}, pack, source)
    result = audit([pack, pack], [first, detail], source, False)
    assert result["status"] == "uncertain" and result["actor_frames"] == 5


def test_unshown_actors_and_missing_frames_cannot_pass(scene):
    source, pack, check = scene
    raw = {"pose_checks": [check]}
    report = audit([pack], [checked_reply(raw, pack, source)], source, False)
    assert report["status"] == "needs_review" and report["missing_frames"] == [47, 48]
    candidate = {"frame_id": 44, "id": "p5", "joints": {"leftWrist": [135, 40]}}
    with pytest.raises(ValueError, match="original-camera"):
        checked_reply({**raw, "pose_review": {"annotations": [candidate]}}, pack, source)


def test_reused_source_id_requires_new_verdict_and_stops_neighbour_expansion(tmp_path, scene):
    source, pack, _ = scene
    for row, frame in zip(pack["brief"]["pose_sequence"], source["frames"]):
        # Reassigned for a single frame and then mapped back to the original player.
        if row["frame_id"] == 44:
            row["actor_id"] = "p9"
            frame["players"][0].update(id="p9", sourceId="p8")
    add_targets(pack, {})
    assert [(r["start"], r["end"]) for r in pack["brief"]["pose_targets"]] == [
        (42, 43),
        (44, 44),
        (45, 46),
    ]
    (tmp_path / "web").mkdir()
    write(tmp_path / "web/data.json", source)
    write(tmp_path / "vlm_plan.json", {})
    previous = {"evidence": {"contacts": [[43, "p8", "rightFoot"]]}}
    focus, _ = pose_focus(tmp_path, tmp_path, previous)
    assert focus == {42: ["p8"], 43: ["p8"]}


def test_pose_focus_bounds_prior_uncertain_and_fix_spans(tmp_path):
    source = {
        "meta": {"fps": 50},
        "frames": [
            {
                "frameId": t,
                "imageSize": [1920, 1080],
                "players": [
                    {"id": "p8", "box": [20, 5, 55, 80]},
                    {"id": "p9", "box": [120, 5, 155, 80]},
                ],
            }
            for t in range(1, 61)
        ],
    }
    (tmp_path / "web").mkdir()
    write(tmp_path / "web/data.json", source)
    write(tmp_path / "vlm_plan.json", {})
    prior = [
        {"id": "p8", "frame_id": 30, "start": 1, "end": 60, **dict.fromkeys(PARTS, "ok"), "head": "uncertain"},
        {"id": "p9", "frame_id": 30, "start": 1, "end": 60, **dict.fromkeys(PARTS, "ok"), "legs": "fix"},
    ]
    focus, _ = pose_focus(tmp_path, tmp_path, None, prior)
    p8_frames = sorted(t for t, names in focus.items() if "p8" in names)
    p9_frames = sorted(t for t, names in focus.items() if "p9" in names)
    assert p8_frames == [28, 29, 30, 31, 32]
    assert 1 in p9_frames and 60 in p9_frames and 30 in p9_frames
    assert len(p9_frames) < 25
