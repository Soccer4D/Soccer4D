"""Chat and API use the same sparse review, per-window coordinates and revision history."""

from __future__ import annotations

import json
from copy import deepcopy

import cv2
import numpy as np
import pytest

from soccer_recon.reconstruction.review_schema import (
    REVIEW_SYSTEM_PROMPT,
    _decode,
    load_review,
    merge_reviews,
    review_user_prompt,
    validate_review,
    write_review,
)
from soccer_recon.reconstruction.visual_review import prepare_ball, write


@pytest.fixture
def replay():
    # The camera looks down, so a horizontal ground displacement of 0.2 m is 2 px.
    frames = []
    for src in range(101, 111):
        frames.append(
            {
                "frameId": src,
                "image": f"frames/{src:011d}.jpg",
                "imageSize": [200, 120],
                "visualUv": [100 + 2 * (src - 101), 60],
                "ballObservation": "visible",
                "xyz": [0.2 * (src - 101), 0.0, 0.11],
                "camera": {
                    "K": [[100.0, 0.0, 100.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]],
                    "R": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
                    "C": [0.0, 0.0, 10.11],
                },
                "players": [{"id": "p1" if src <= 105 else "p3"}, {"id": "p2"}],
            }
        )
    return {"frames": frames, "meta": {"fps": 25}}


def window(*ids):
    return {
        "window_id": 1,
        "frame_ids": list(ids or range(101, 111)),
        "brief": {"source_size": [200, 120], "actors": [["p1", "away", 101, 105, 104]]},
    }


def test_empty_reply_roundtrip_and_lock(tmp_path, replay):
    base = tmp_path / "initial"
    output = tmp_path / "review"
    patch = validate_review("{}", window(), replay)
    state = merge_reviews([patch], replay)
    assert patch["detail_frames"] == []
    assert state["pose_review"]["annotations"] == []
    assert state["evidence"]["image_centres"] == []
    before = deepcopy(state)
    assert write_review(state, base, output) == load_review(output) == before
    assert merge_reviews([patch], replay, previous=state) == before
    (output / "prediction_lock.sha256").touch()
    with pytest.raises(ValueError):
        write_review(state, base, output)
    with pytest.raises(ValueError):
        write_review(state, base, base)


def test_scene_notes_do_not_change_pose_or_ball_observations(replay):
    note = "第103帧场边有固定残影。"
    patch = validate_review({"evidence": {"notes": [note]}}, window(), replay)
    merged = merge_reviews([patch, patch], replay)
    assert merged["evidence"].pop("notes") == [note]
    merged["evidence"]["notes"] = []
    assert merged == merge_reviews([], replay)
    with pytest.raises(ValueError, match="Unknown evidence"):
        validate_review({"evidence": {"use_near_board": True}}, window(), replay)


def test_prompt_and_saved_reply_share_coordinates_and_support_undo(replay):
    patch = {
        "detail_frames": [103, 103, 101],
        "evidence": {
            "image_centres": [[102, 112.25, 62]],
            "contacts": [[102, "p1", "rightToe"]],
            "occlusion_order": [[101, 104, "p1", "front"]],
            "notes": ["右脚外侧触球。"],
        },
        "team": {
            "assignments": [{"id": "p1", "start": 102, "end": 103, "kit": "home", "note": "白底蓝条"}]
        },
        "pose_review": {
            "annotations": [
                {"id": "p1", "frame_id": 102, "joints": {"rightToe": [111, 63], "head": [118, 13]}}
            ]
        },
    }
    pack = window(101, 102, 103, 104)
    direct = validate_review(patch, pack, replay)
    encoded = validate_review("```json\n" + json.dumps(patch) + "\n```", pack, replay)
    assert direct == encoded == validate_review(encoded, pack, replay)
    assert direct["detail_frames"] == [101, 103]
    state = merge_reviews([direct], replay)
    original = deepcopy(state)
    brief = json.loads(review_user_prompt(pack, previous=state).split("\n", 1)[1])
    # Inferred shirt assignments span an entire shot. The next prompt must keep the editable source key.
    assert brief["previous"]["team"]["assignments"] == patch["team"]["assignments"]
    assert state["team"]["assignments"][0]["start"] == 101
    assert not json.loads(review_user_prompt(window(110), previous=state).split("\n", 1)[1])["previous"][
        "pose_review"
    ]["annotations"]
    revision = {
        "remove": {
            "assignments": [[102, 103, "p1"]],
            "contacts": [[102, "p1"]],
            "occlusion_order": [[101, 104, "p1"]],
        },
        "pose_review": {
            "annotations": [
                {"id": "p1", "frame_id": 102, "joints": {"rightToe": None, "leftToe": [97, 60]}}
            ]
        },
    }
    new = merge_reviews([validate_review(revision, pack, replay)], replay, previous=state)
    assert state == original
    assert new["team"]["assignments"] == []
    assert new["evidence"]["contacts"] == new["evidence"]["occlusion_order"] == []
    assert new["pose_review"]["annotations"][0]["joints"] == {"head": [118, 13], "leftToe": [97, 60]}


def test_merged_visibility_precedence_and_distinct_measurements(replay):
    first = {
        "image_centres": [[101, 20, 31]],
        "unresolved": [102],
        "offscreen": [103, 104],
        "inferred_bounces": [105],
    }
    second = {
        "image_centres": [[103, 10, 23]],
        "offscreen": [102],
        "unresolved": [101],
        "position_priors": [[101, 2, 3, 0.7]],
        "rejected_bounces": [105],
    }
    initial, final = [validate_review({"evidence": e}, window(), replay) for e in (first, second)]
    merged = merge_reviews([initial, final], replay)["evidence"]
    prior, uv, source = prepare_ball(replay, merged, {})
    assert source[:5].tolist() == ["estimated", "offscreen", "image_review", "offscreen", "detector"]
    assert np.isnan(uv[[0, 1, 3]]).all()
    np.testing.assert_allclose(prior[0], [2, 3, 0.7])
    np.testing.assert_array_equal(uv[2], [10, 23])
    assert merged["inferred_bounces"] == [] and merged["rejected_bounces"] == [105]


def test_identity_link_propagation_stops_at_cut_and_supports_rollback(replay):
    a = validate_review(
        {"team": {"assignments": [{"id": "p1", "start": 104, "end": 104, "kit": "home"}]}},
        window(104),
        replay,
    )
    b = validate_review(
        {"team": {"links": [{"from": "p1", "to": "p3", "frame_id": 106}]}}, window(106), replay
    )
    state = merge_reviews([a, b], replay)
    assert [p["id"] for p in state["team"]["assignments"]] == ["p1", "p3"]
    for repair in ({"remove": {"links": [[106, "p3"]]}}, {"evidence": {"cuts": [106]}}):
        result = merge_reviews([validate_review(repair, window(106), replay)], replay, previous=state)
        assert [p["id"] for p in result["team"]["assignments"]] == ["p1"]
    invalid = validate_review(
        {"team": {"links": [{"from": "p2", "to": "p3", "frame_id": 106}]}}, window(106), replay
    )
    with pytest.raises(ValueError, match="duplicate"):
        merge_reviews([invalid], replay)


def test_second_keeper_and_partial_palette(tmp_path, replay):
    base, output = tmp_path / "base", tmp_path / "out"
    base.mkdir()
    write(
        base / "vlm_plan.json",
        {"kits": {"home": {"shirt_rgb": [230, 240, 250], "shorts_rgb": [28, 29, 31]}}},
    )
    change = {
        "assignments": [{"id": "p2", "kit": "gk_away", "start": 106, "end": 110}],
        "kits": {"home": {"stripe_style": "vertical"}},
    }
    bad = merge_reviews([validate_review({"team": change}, window(), replay)], replay)
    with pytest.raises(ValueError, match="Missing reviewed kit"):
        write_review(bad, base, output)
    assert not (output / "evidence.json").exists()
    change["kits"]["gk_away"] = {"shirt_rgb": [217, 221, 22]}
    result = write_review(
        merge_reviews([validate_review({"team": change}, window(), replay)], replay), base, output
    )
    assert result["team"]["kits"]["home"]["shorts_rgb"] == [28, 29, 31]
    assert result["team"]["kits"]["gk_away"]["socks_rgb"] == [217, 221, 22]
    assert load_review(output) == result


@pytest.mark.parametrize(
    "reply",
    [
        '{"evidence": {}, "evidence": {}}',
        {"unexpected": []},
        {"evidence": {"image_centres": [[101, 200, 10]]}},
        {"evidence": {"image_centres": [[101, 100, float("nan")]]}},
        {"evidence": {"contacts": [[101, "p3", "leftToe"]]}},
        {"evidence": {"height_guides": [[101, 102, -1.0]]}},
        {"evidence": {"contacts": [[101, "p1", "unknown"]]}},
        {"evidence": {"uncertain": [[103, 101]]}},
        {"evidence": {"offscreen": [103], "unresolved": [103]}},
        {"evidence": {"image_centres": [[101, 22, 23], [101, 24, 23]]}},
        {"evidence": {"position_priors": [[102, 0, 0, -2]]}},
        {"evidence": {"occlusion_order": [[101, 102, "p2", "left"]]}},
        {"evidence": {"image_centres": [[105, 5, 5]]}},
        {"pose_review": {"annotations": [{"id": "p1", "frame_id": 101, "joints": {"leftHeel": [50, 22]}}]}},
        {"team": {"kits": {"home": {"shirt_rgb": [1, 256, 10]}}}},
        {"team": {"links": [{"from": "p1", "to": "p1", "frame_id": 102}]}},
        {
            "flights": [
                {"contacts": [101, 108], "rejected_from_visual_review": {"106": "outside requested window"}}
            ]
        },
        {"remove": {"uncertain": [[109, 110]]}},
    ],
)
def test_invalid_visual_response_is_rejected_before_merging(replay, reply):
    with pytest.raises(ValueError):
        validate_review(reply, window(101, 102, 103), replay)


def head(*keys, actor="p2", **kwargs):
    return {
        "id": actor,
        "keyframes": [list(row) for row in keys],
        "note": "The profile turns toward screen right.",
        **kwargs,
    }


def bound(**kwargs):
    return {"id": "p1", "frame_id": 103, "joint": "rightWrist", "xyxy_px": [10, 20, 24, 29], **kwargs}


def test_shared_pose_contract_and_optional_runner_fields(replay):
    for key in (
        "head_orientations",
        "silhouette_bounds",
        "screen_right_yaw",
        "解剖左右",
        "遮挡",
        "gait",
        "free_arms",
    ):
        assert key in REVIEW_SYSTEM_PROMPT
    extra = {"pose_checks": []}
    assert _decode(json.dumps(extra), extra_fields=("pose_checks",)) == extra
    with pytest.raises(ValueError, match="Unknown"):
        validate_review(extra, window(), replay)
    with pytest.raises(ValueError, match="Duplicate"):
        _decode('{"pose_checks":[],"pose_checks":[]}', extra_fields=("pose_checks",))


def gait(**kwargs):
    return {
        "id": "p2",
        "start": 101,
        "end": 103,
        "mode": "stride",
        "note": "101–103 直线追球",
        **kwargs,
    }


def test_gait_round_trip_and_undo_from_sparse_detail(tmp_path, replay):
    rows = [
        gait(),
        gait(mode="plant", side="left", note="左鞋沿同一草皮压低"),
        gait(mode="swing", side="right", note="右袜离地"),
        gait(mode="free_arms", note="双臂举起"),
        gait(mode="free", start=104, end=105, note="104 开始急转"),
    ]
    raw = {"pose_review": {"gait": rows}}
    patch = validate_review(json.dumps(raw), window(), replay)
    assert validate_review(patch, window(), replay) == patch
    old = merge_reviews([patch], replay)
    assert old["pose_review"]["gait"] == rows
    assert old["evidence"]["contacts"] == []
    assert merge_reviews([patch], replay, previous=old) == old
    assert write_review(old, tmp_path / "base", tmp_path / "review") == old
    assert load_review(tmp_path / "review") == old
    pack = window(102, 107)
    prompt = json.loads(review_user_prompt(pack, previous=old).split("\n", 1)[1])
    assert prompt["previous"]["pose_review"]["gait"] == rows[:4]
    remove = {"gait": [[101, 103, "p2", "plant", "left"], [101, 103, "p2", "free_arms"]]}
    undo = validate_review({"remove": remove}, pack, replay)
    changed = merge_reviews([undo], replay, previous=old)
    assert changed["pose_review"]["gait"] == [rows[0], rows[2], rows[4]]
    assert old["pose_review"]["gait"] == rows
    correction = gait(start=102, end=102, mode="swing", side="left", note="102 左鞋已经离地")
    update = validate_review({"remove": remove, "pose_review": {"gait": [correction]}}, pack, replay)
    assert merge_reviews([update], replay, previous=old)["pose_review"]["gait"][-1] == correction


def test_gait_omission_preserves_legacy_and_explicit_empty_states(replay):
    legacy = merge_reviews([], replay)
    patch = validate_review({"pose_review": {"gait": []}}, window(), replay)
    assert "gait" not in legacy["pose_review"]
    assert merge_reviews([patch], replay, previous=legacy) == legacy
    legacy["pose_review"]["gait"] = []
    assert merge_reviews([], replay, previous=legacy) == legacy


@pytest.mark.parametrize(
    "bad",
    [
        gait(start=True),
        gait(start=101.0),
        gait(end=100),
        gait(start=103, end=101),
        gait(end=104),
        gait(id="p3"),
        gait(mode="run"),
        gait(mode="plant"),
        gait(mode="swing", side="L"),
        gait(side="right"),
        gait(mode="free", side=None),
        gait(mode="free_arms", side="left"),
        gait(note=" "),
        gait(contact=True),
    ],
)
def test_invalid_gait(replay, bad):
    with pytest.raises(ValueError):
        validate_review({"pose_review": {"gait": [bad]}}, window(101, 102, 103), replay)


@pytest.mark.parametrize(
    "bad",
    [
        [101, 103, "p2"],
        [101, 103, "p2", "swing"],
        [101, 103, "p2", "plant", "near"],
        [101, 103, "p2", "stride", "left"],
        [101, 103, "p3", "stride"],
        [103, 101, "p2", "stride"],
        [104, 105, "p2", "stride"],
    ],
)
def test_invalid_gait_removal(replay, bad):
    with pytest.raises(ValueError):
        validate_review({"remove": {"gait": [bad]}}, window(102), replay)


def test_gait_requires_each_original_observation_and_stable_identity(replay):
    data = {"pose_review": {"gait": [gait()]}}
    pack = window(101, 102, 103)
    with pytest.raises(ValueError, match="absolute"):
        validate_review(data, window(101, 103), replay)
    pack["brief"]["pose_sequence"] = [{"id": "p2", "frame_id": t} for t in (101, 103)]
    with pytest.raises(ValueError, match="comparison"):
        validate_review(data, pack, replay)
    pack["brief"]["pose_sequence"].append({"id": "p2", "frame_id": 102})
    patch = validate_review(data, pack, replay)
    for event in (
        {"evidence": {"cuts": [102]}},
        {"team": {"links": [{"from": "p1", "to": "p2", "frame_id": 102}]}},
    ):
        with pytest.raises(ValueError, match="cut|identity"):
            validate_review({**data, **event}, pack, replay)
        with pytest.raises(ValueError, match="cut|identity"):
            merge_reviews([patch, validate_review(event, window(102), replay)], replay)
    for change in (
        {"id": "p3"},
        {"visible": False},
        {"sourceId": None},
        {"sourceId": "p3"},
    ):
        edited = deepcopy(replay)
        edited["frames"][1]["players"][1].update(change)
        with pytest.raises(ValueError):
            validate_review(data, pack, edited)
    replay["frames"][1]["cutBefore"] = True
    with pytest.raises(ValueError, match="cut"):
        validate_review(data, pack, replay)
    del replay["frames"][1]
    with pytest.raises(ValueError):
        validate_review(data, pack, replay)


@pytest.mark.parametrize(
    "a,b",
    [
        (gait(), gait(mode="free")),
        (gait(mode="plant", side="left"), gait(mode="swing", side="left")),
    ],
)
def test_gait_conflicts_at_shared_endpoints_and_across_rounds(replay, a, b):
    b = dict(b, start=103, end=105)
    with pytest.raises(ValueError, match="Conflicting gait"):
        validate_review({"pose_review": {"gait": [a, b]}}, window(), replay)
    first, second = [validate_review({"pose_review": {"gait": [x]}}, window(), replay) for x in (a, b)]
    with pytest.raises(ValueError, match="Conflicting gait"):
        merge_reviews([second], replay, previous=merge_reviews([first], replay))


def test_head_tracks_merge_across_windows_and_undo_from_detail(tmp_path, replay):
    def patch(pack, *tracks):
        return validate_review({"pose_review": {"head_orientations": list(tracks)}}, pack, replay)

    units = ["frame_id", "world_yaw_deg", "elevation_deg", "roll_deg"]
    left = head([101, 170, 0, 0], [104, -170, 3, 10], units=units)
    right = head([106, -155, -2, 0], [109, -148, -2, 0])
    first = patch(window(101, 102, 103, 104), left)
    last = patch(window(106, 107, 108, 109), right)
    old = merge_reviews([first, last], replay)
    # Only the first track intersects this sparse pack. Undo still needs its absolute ends.
    prompt = review_user_prompt(window(103, 110), previous=old)
    assert json.loads(prompt.split("\n", 1)[1])["previous"]["pose_review"]["head_orientations"] == [left]
    detail = head([103, 179, 1, 2], [106, -160, 2, 0])
    change = patch(window(103, 106), detail)
    state = merge_reviews([change], replay, previous=old)
    assert old["pose_review"]["head_orientations"] == [left, right]
    (merged,) = state["pose_review"]["head_orientations"]
    assert merged["units"] == units
    assert merged["keyframes"] == [
        [101, 170, 0, 0],
        [103, 179, 1, 2],
        [104, -170, 3, 10],
        [106, -160, 2, 0],
        [109, -148, -2, 0],
    ]
    assert state == merge_reviews([change], replay, previous=state)
    assert (
        write_review(state, tmp_path / "base", tmp_path / "out") == load_review(tmp_path / "out") == state
    )
    remove = {"remove": {"head_orientations": [[101, 109, "p2"]]}}
    undo = validate_review(remove, window(104), replay)
    assert merge_reviews([undo], replay, previous=state)["pose_review"]["head_orientations"] == []
    with pytest.raises(ValueError, match="outside window"):
        validate_review(remove, window(110), replay)


@pytest.mark.parametrize(
    "track",
    [
        head(),
        head([101, 0, 0, 0]),
        head([101, 0, 0, 0], [101, 0, 0, 0]),
        head([103, 0, 0, 0], [101, 0, 0, 0]),
        head([101.0, 0, 0, 0], [103, 0, 0, 0]),
        head([101, 0, 0, 0], [104, 0, 0, 0]),
        head([101, True, 0, 0], [103, 0, 0, 0]),
        head([101, 181, 0, 0], [103, 0, 0, 0]),
        head([101, 0, 91, 0], [103, 0, 0, 0]),
        head([101, 0, 0, -181], [103, 0, 0, 0]),
        head([101, 0, float("nan"), 0], [103, 0, 0, 0]),
        head([101, 0, 0, 0], [103, 0, 0, 0], units=["radians"]),
        head([101, 0, 0, 0], [103, 0, 0, 0], actor="p3"),
        head([101, 0, 0, 0], [103, 0, 0, 0], weight=99),
    ],
)
def test_invalid_head_keyframes(replay, track):
    with pytest.raises(ValueError):
        validate_review({"pose_review": {"head_orientations": [track]}}, window(101, 103), replay)


def test_head_track_continuity_and_later_cut_or_identity_evidence(replay):
    track = head([101, 0, 0, 0], [103, 30, 0, 0])
    data = {"pose_review": {"head_orientations": [track]}}
    update = validate_review(data, window(101, 103), replay)
    for event in (
        {"evidence": {"cuts": [102]}},
        {"team": {"links": [{"from": "p1", "to": "p2", "frame_id": 102}]}},
    ):
        with pytest.raises(ValueError, match="cut|identity"):
            validate_review({**data, **event}, window(), replay)
        with pytest.raises(ValueError, match="cut|identity"):
            merge_reviews([update, validate_review(event, window(102), replay)], replay)
    for change in ({"visible": False}, {"id": "p3"}, {"sourceId": "p3"}, {"sourceId": None}):
        edited = deepcopy(replay)
        edited["frames"][1]["players"][1].update(change)
        with pytest.raises(ValueError):
            validate_review(data, window(101, 103), edited)
    overlap = head([103, 30, 0, 0], [104, 60, 0, 0])
    with pytest.raises(ValueError, match="Overlapping"):
        validate_review({"pose_review": {"head_orientations": [track, overlap]}}, window(), replay)
    replay["frames"][1]["cutBefore"] = True
    with pytest.raises(ValueError, match="cut"):
        validate_review(data, window(101, 103), replay)
    del replay["frames"][1]
    with pytest.raises(ValueError):
        validate_review(data, window(101, 103), replay)


def test_new_pose_anchors_require_visible_comparisons_when_sequences_enabled(replay):
    pack = window(101, 102, 103)
    pack["brief"]["pose_sequence"] = [
        {"frame_id": 101, "id": "p1"},
        {"frame_id": 103, "id": "p2"},
    ]
    track = head([101, 30, 0, 0], [103, 40, 0, 0], actor="p1")
    for pose in (
        {"annotations": [{"frame_id": 103, "id": "p1", "joints": {"head": [23, 11]}}]},
        {"head_orientations": [track]},
        {"silhouette_bounds": [bound()]},
    ):
        with pytest.raises(ValueError, match="comparison"):
            validate_review({"pose_review": pose}, pack, replay)
    pack["brief"]["sampled_frames"] = [103]
    edits = {"pose_review": {"head_orientations": [track], "silhouette_bounds": [bound()]}}
    assert validate_review(edits, pack, replay)["pose_review"] == edits["pose_review"]
    replay["frames"][2]["players"][0]["box"] = [210, 40, 230, 90]
    with pytest.raises(ValueError, match="outside source"):
        validate_review(edits, pack, replay)
    replay["frames"][2]["players"][0]["box"] = None
    replay["frames"][2]["shotId"] = "next"
    with pytest.raises(ValueError, match="cut"):
        validate_review(edits, pack, replay)


def test_silhouette_template_points_are_distinct_and_frozen_depth_survives(replay):
    pack = window(103)
    offset = [-0.14, -0.03, 0]
    pack["brief"]["silhouette_offsets"] = {"rightWrist": [offset]}
    wrist = bound(behind_pelvis_m=0.1, note="The torso hides the far wrist.")
    hand = bound(local_offset_m=offset)
    patch = validate_review({"pose_review": {"silhouette_bounds": [wrist, hand]}}, pack, replay)
    assert validate_review(patch, pack, replay) == patch
    state = merge_reviews([patch], replay)
    # A trusted legacy fit can retain a non-preset depth without permitting it in model replies.
    state["pose_review"]["silhouette_bounds"][0]["behind_pelvis_m"] = 0.23
    state["pose_review"]["metadata"] = {"version": 3}
    state["evidence"]["notes"] = ["second", "first"]
    assert state == merge_reviews([], replay, previous=state)
    outside = json.loads(review_user_prompt(window(102), previous=state).split("\n", 1)[1])
    assert outside["previous"]["pose_review"]["silhouette_bounds"] == []
    changes = {"pose_review": {"silhouette_bounds": [bound(xyxy_px=[11, 20, 24, 29])]}}
    new = merge_reviews([validate_review(changes, pack, replay)], replay, previous=state)
    assert new["pose_review"]["metadata"] == {"version": 3}
    a, b = new["pose_review"]["silhouette_bounds"]
    assert a["behind_pelvis_m"] == 0.23 and a["xyxy_px"][0] == 11
    assert b == hand
    for key, expected in (([103, "p1", "rightWrist"], [hand]), ([103, "p1", "rightWrist", offset], [a])):
        undo = validate_review({"remove": {"silhouette_bounds": [key]}}, pack, replay)
        cleared = merge_reviews([undo], replay, previous=new)
        assert cleared["pose_review"]["silhouette_bounds"] == expected


@pytest.mark.parametrize(
    "bad",
    [
        bound(id="p3"),
        bound(frame_id=102),
        bound(joint="rightFinger"),
        bound(xyxy_px=[2, 3, 2, 4]),
        bound(xyxy_px=[2, 3, 6, 2]),
        bound(xyxy_px=[2, 3, 100, 120]),
        bound(xyxy_px=[-1, 3, 4, 5]),
        bound(xyxy_px=[2, 3, float("inf"), 29]),
        bound(local_offset_m=[0.1, 0, 0]),
        bound(local_offset_m=[0, 0]),
        bound(behind_pelvis_m=-0.1),
        bound(behind_pelvis_m=0.1, note="  "),
        bound(behind_pelvis_m=0.23, note="Occluded"),
        bound(behind_pelvis_m=0.1, note="Occluded", joint="head"),
        bound(weight=80),
    ],
)
def test_invalid_silhouette_bound(replay, bad):
    pack = window(103)
    pack["brief"]["silhouette_offsets"] = {"leftWrist": [[0.1, 0, 0]]}
    with pytest.raises(ValueError):
        validate_review({"pose_review": {"silhouette_bounds": [bad]}}, pack, replay)


def test_cross_window_flight_uses_only_inspected_pixels_and_respects_cuts(replay):
    first = validate_review(
        {
            "flights": [
                {
                    "contacts": [{"frame_id": 101, "xyz": [0, 0, 0.4]}, 110],
                    "image_landmarks": [[101, 100, 60], [104, 105, 61]],
                    "accepted_from_visual_review": [[101, 104]],
                    "rejected_from_visual_review": {"103": "occlusion"},
                }
            ]
        },
        window(101, 102, 103, 104),
        replay,
    )
    last = validate_review(
        {
            "flights": [
                {
                    "contacts": [101, 110],
                    "image_landmarks": [[110, 118, 60]],
                    "accepted_from_visual_review": [[106, 110]],
                }
            ]
        },
        window(106, 109, 110),
        replay,
    )
    state = merge_reviews([first, last], replay)
    flight = state["flights"][0]
    assert flight["accepted_from_visual_review"] == [[101, 102], [104, 104], [106, 106], [109, 110]]
    assert flight["contacts"][0]["xyz"] == [0, 0, 0.4]
    assert [r[0] for r in flight["image_landmarks"]] == [101, 104, 110]
    for event in ({"cuts": [102]}, {"inferred_bounces": [102]}, {"contacts": [[102, "p1", "leftToe"]]}):
        with pytest.raises(ValueError):
            merge_reviews([validate_review({"evidence": event}, window(), replay)], replay, previous=state)
        with pytest.raises(ValueError, match="cut|bounce"):
            validate_review(
                {"evidence": event, "flights": [{"contacts": [101, 110]}]},
                window(),
                replay,
            )


def test_flight_fit_on_source_images_then_cache_and_undo(tmp_path, replay):
    base, output = tmp_path / "base", tmp_path / "review"
    (base / "web").mkdir(parents=True)
    (base / "raw_jsons").mkdir()
    for f in replay["frames"]:
        fid = f["frameId"]
        im = np.zeros((120, 200, 3), dtype=np.uint8)
        if fid in (105, 106, 110):
            f["ballObservation"] = "offscreen"
        else:
            cv2.circle(im, tuple(f["visualUv"]), 3, (255, 255, 255), -1)
        assert cv2.imwrite(str(base / "raw_jsons" / f"{fid:011d}.jpg"), im)
    write(base / "web/data.json", replay)
    patch = validate_review(
        {
            "flights": [
                {
                    "contacts": [101, 110],
                    "accepted_from_visual_review": [[101, 109]],
                    "rejected_from_visual_review": {"105": "behind player"},
                }
            ]
        },
        window(),
        replay,
    )
    state = write_review(merge_reviews([patch], replay), base, output)
    assert state == load_review(output)
    _, uv, source = prepare_ball(replay, state["evidence"], state["flight_result"])
    assert source[0] == "flight_review" and source[-1] == "offscreen"
    assert source[4:6].tolist() == ["estimated", "estimated"]
    assert np.isnan(uv[4:6]).all()
    np.testing.assert_allclose(uv[1], [102, 60], atol=0.5)
    # The next round needs no source images when all flight inputs were unchanged.
    for im in (base / "raw_jsons").glob("*.jpg"):
        im.unlink()
    assert write_review(merge_reviews([], replay, previous=state), base, output) == state
    undo = validate_review({"remove": {"flights": [[101, 110]]}}, window(105), replay)
    cleared = write_review(merge_reviews([undo], replay, previous=state), base, output)
    assert cleared["flights"] == [] and "flight_result" not in cleared
    assert not (output / "flight/review.json").exists()


def test_rejected_from_visual_review_expands_inclusive_frame_ranges(replay):
    patch = validate_review(
        {
            "flights": [
                {
                    "contacts": [101, 110],
                    "rejected_from_visual_review": {"102-104": "motion blur", "106": "occluded"},
                }
            ]
        },
        window(101, 102, 103, 104, 105, 106),
        replay,
    )
    assert patch["flights"][0]["rejected_from_visual_review"] == {
        "102": "motion blur",
        "103": "motion blur",
        "104": "motion blur",
        "106": "occluded",
    }
    with pytest.raises(ValueError):
        validate_review(
            {"flights": [{"contacts": [101, 110], "rejected_from_visual_review": {"105-103": "inverted"}}]},
            window(101, 102, 103, 104, 105, 106),
            replay,
        )


def test_review_user_prompt_filters_previous_staff_to_local_actors(replay):
    first = validate_review({"evidence": {"staff": ["p1"]}}, window(101, 102, 103), replay)
    second = validate_review({"evidence": {"staff": ["p3"]}}, window(106, 107, 108), replay)
    state = merge_reviews([first, second], replay)
    assert state["evidence"]["staff"] == ["p1", "p3"]
    local_pack = window(101, 102, 103)
    local_pack["brief"]["actors"] = [["p1", "away", 101, 103, 102]]
    prompt = json.loads(review_user_prompt(local_pack, previous=state).split("\n", 1)[1])
    assert prompt["previous"]["evidence"]["staff"] == ["p1"]
    empty_pack = window(101, 102)
    empty_pack["brief"]["actors"] = []
    empty_prompt = json.loads(review_user_prompt(empty_pack, previous=state).split("\n", 1)[1])
    assert empty_prompt["previous"]["evidence"]["staff"] == []


def test_review_user_prompt_compacts_pose_sequence_and_gait_views(replay):
    pack = window(101, 102)
    pack["brief"]["pose_sequence"] = [
        {
            "frame_id": 101,
            "id": "p1",
            "actor_id": "p1",
            "kit": "away",
            "crop": [10, 20, 40, 40],
            "head_crop": [15, 22, 12, 10],
            "yaw": 12.345,
            "elevation": -4.56,
            "roll": 0.12,
            "screen_right_yaw": 18.78,
            "relative_yaw": -6.43,
            "page": "pose_sequence_01.jpg",
        }
    ]
    pack["brief"]["gait_views"] = [{"id": "p1", "frame_id": 101, "page": "gait_sequence_01.jpg"}]
    prompt = json.loads(review_user_prompt(pack).split("\n", 1)[1])
    assert prompt["brief"]["pose_sequence_cols"][:3] == ["frame_id", "id", "actor_id"]
    assert prompt["brief"]["pose_sequence"] == [
        [
            101,
            "p1",
            "p1",
            "away",
            [10, 20, 40, 40],
            [15, 22, 12, 10],
            12.3,
            -4.6,
            0.1,
            18.8,
            -6.4,
            "pose_sequence_01.jpg",
        ]
    ]
    assert prompt["brief"]["gait_views_cols"] == ["id", "frame_id", "page"]
    assert prompt["brief"]["gait_views"] == [["p1", 101, "gait_sequence_01.jpg"]]
    assert isinstance(pack["brief"]["pose_sequence"][0], dict)


def test_occlusion_order_rejects_far_player_vs_player_pairs(replay):
    edited = deepcopy(replay)
    for f in edited["frames"]:
        f["players"][0]["box"] = [90, 40, 110, 80]
        f["players"][1]["box"] = [10, 10, 20, 30]
    validate_review({"evidence": {"occlusion_order": [[101, 103, "p1", "front"]]}}, window(), edited)
    with pytest.raises(ValueError, match="ball-vs-player"):
        validate_review({"evidence": {"occlusion_order": [[101, 103, "p2", "front"]]}}, window(), edited)


def test_solve_flights_rejects_poor_ballistic_reprojection(tmp_path, replay):
    base, output = tmp_path / "base", tmp_path / "review"
    (base / "web").mkdir(parents=True)
    (base / "raw_jsons").mkdir()
    for f in replay["frames"]:
        fid = f["frameId"]
        im = np.zeros((120, 200, 3), dtype=np.uint8)
        u = 100 + 2 * (fid - 101)
        v = 30 if fid % 2 == 0 else 95
        f["visualUv"] = [u, v]
        cv2.circle(im, (u, v), 3, (255, 255, 255), -1)
        assert cv2.imwrite(str(base / "raw_jsons" / f"{fid:011d}.jpg"), im)
    write(base / "web/data.json", replay)
    patch = validate_review(
        {
            "flights": [
                {
                    "contacts": [101, 110],
                    "image_landmarks": [[101, 100, 95], [104, 106, 30], [107, 112, 95], [110, 118, 30]],
                    "accepted_from_visual_review": [[101, 110]],
                }
            ]
        },
        window(),
        replay,
    )
    with pytest.raises(ValueError, match="ballistic fit rejected"):
        write_review(merge_reviews([patch], replay), base, output)
