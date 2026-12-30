"""Source-aligned player selection and explicit review of the rendered motion."""

from __future__ import annotations

import math
from collections import defaultdict

from .visual_review import read

# Surface samples on the shared SMPL-X template, in joint-local metres.
OFFSETS = {
    "head": [[0, 0.16, 0.01], [-0.011, 0.013, 0.118]],
    "leftWrist": [[0.142, -0.03, -0.01]],
    "rightWrist": [[-0.142, -0.03, -0.01]],
}
PARTS = ("head", "torso", "arms", "legs", "occlusion")
CHECK_PROMPT = """
本窗有连续动作对照图。逐帧检查每张 pose_sequence 图片中的原图、左右骨架、实际渲染和头肩特写。
若有 brief.gait_views，逐行读取全部 gait_sequence_*.jpg，对照同帧原画、预测骨架、原机位渲染、侧跟和后跟。按 brief.gait_alerts 定位可疑区间，对照前后帧复核，不可将提示直接判为错误。
贴防、卡位、抢断或变向时，单独核对张腿宽度、屈膝、躯干侧倾和手臂与对手的相对位置。即使球员质心仍在前移，也不能仅凭速度把这些动作判为直跑。
先用连续原画区分普通跑动、减速换步和特殊动作。逐次核对哪侧落地、承重、蹬离、向前摆动，观察后脚是否横甩、支撑脚是否滑动或异常踮起，双膝、小腿或鞋是否穿过对侧腿。若提供跟随、侧面等补充视角，结合原机位检查腿间距、脚背方向和对侧摆臂。补充视角是模型输出，不能当成原片的可见脚位。说明重叠、遮挡及身份不清的起止帧，不可据球心、跑向或模型颜色猜解剖侧或触球。
对 brief.pose_targets 的每一项，检查该人在所列时段的所有对照和动作转折，复制该项的 frame_id 和 id 作为回复键。
在顶层增加必填的 "pose_checks" 数组，每项格式为
{"frame_id":f,"id":id,"head":"ok","torso":"ok","arms":"ok","legs":"ok","occlusion":"ok","note":"给出能区分朝向、左右和支撑侧的原片证据及相关帧号"}。
以上只是字段示意。逐项判断头部俯仰转向、躯干正背、左右手臂、支撑脚和摆动腿、遮挡先后。值只能是 ok（原片支持）、fix（存在错误）、uncertain（证据不足）。没有证据不得填 ok，不可只返回 {}。即便误差很小也要独立看脸和手脚。重点提示只用于排查，不是原片真值。
"""
EDIT_PROMPT = """
贴防和抢断要依据可见的髋膝踝和身体轮廓修订，必要时用 free 解除直跑约束。
每个 fix 必须同时提交对应人物、时段和部位的有效修订。躯干需肩、髋或脊柱等依据，手臂需肩肘腕等，腿需髋膝踝脚等。遮挡需轮廓或球与人的遮挡顺序。头的朝向错需用 head_orientations，单个 head 像素不能纠正朝向。必要时先请求 detail_frames 看清相邻帧。没有可靠依据时按项报告 uncertain，写明模糊或遮挡发生在哪些帧。
也可依据原片修订 pose_review.gait。stride、plant、swing 只对应腿部，free_arms 只对应手臂，free 对应腿部和手臂。仅重述已有步态或修改说明不能算修正。请分开记录触球前的支撑、出脚、随挥及恢复普通跑动的区间。
"""
JOINT_PROMPT = """
本次将能同时判断的修正合并到一份回复。先逐人看完所有原画和各视角，再沿同一时间轴复核动作与球。
重点检查支撑脚、挥腿、球心和遮挡边界是否相互矛盾。检查触球前后相邻帧的穿透、头颈和左右脚突变，
用原片可见的相邻帧补齐约束。对方被挡住的关节、朝向和距离保留不确定性，不能用猜测填满。
若已给出上一轮证据，同时验收本轮实际渲染。只提交有新图像依据的必要修订，保留所有目标的逐项判断。
提交前核对 pose_checks 与 flights 都是顶层字段。逐项核对目标键。gait 的每个区间须有逐帧对照，
rejected_from_visual_review 使用帧号到原因的对象。不得把预期修正后的效果当作本次已经看到的渲染。
"""
VERIFY_PROMPT = """
本次是最后一次拟合后的独立验收。只输出含 pose_checks 的对象。标明实际渲染中仍存在的 fix 或 uncertain，说明原片依据。此轮不再修改拟合或请求补图。
"""


def _near_ball(frame):
    uv = frame.get("visualUv") or frame.get("reprojection")
    if not uv or frame.get("ballObservation") == "offscreen":
        return []
    people = []
    for p in frame["players"]:
        name = p.get("sourceId", p["id"])
        if not name or not p.get("box"):
            continue
        x, y, r, b = p["box"]
        # Work in apparent player heights across both wide shots and zooms.
        scale = max(b - y, r - x, 1)
        gap = math.hypot(max(x - uv[0], 0, uv[0] - r), max(y - uv[1], 0, uv[1] - b))
        if gap < 0.8 * scale:
            people.append((gap / scale, name, p.get("team", "").startswith("gk")))
    return sorted(people)


def pose_focus(base, replay, previous, prior_checks=()):
    """Pin contacts, saves, their neighbours and previous edits across window edges."""
    from .review_diagnostics import alerts

    data = read(replay / "web/data.json")
    frames = {f["frameId"]: f for f in data["frames"]}
    available = {t: {p.get("sourceId", p["id"]): p["id"] for p in f["players"]} for t, f in frames.items()}
    state = previous or {}
    ev = state.get("evidence", {})
    pose = state.get("pose_review", {})
    cuts = {
        t
        for t, f in frames.items()
        if f.get("cutBefore") or (t - 1 in frames and f.get("shotId") != frames[t - 1].get("shotId"))
    } | set(ev.get("cuts", []))
    changes = {(r["frame_id"], r["to"]) for r in state.get("team", {}).get("links", [])}
    events = defaultdict(list)
    focus = defaultdict(set)
    radius = max(1, round(data["meta"]["fps"] * 0.10))
    # The first touch, swing and follow-through can fall in separate windows.
    action_radius = max(radius, round(data["meta"]["fps"] * 0.28))

    def pin(t, name, reason, margin=0):
        if not name or name not in available.get(t, ()):
            return
        if reason not in events[t, name]:
            events[t, name].append(reason)
        focus[t].add(name)
        for direction in (-1, 1):
            for step in range(1, margin + 1):
                u = t + step * direction
                boundary = max(u, u - direction)
                if (
                    available.get(u, {}).get(name) != available[t][name]
                    or boundary in cuts
                    or (boundary, name) in changes
                ):
                    break
                focus[u].add(name)

    kicks = {r["frame_id"] for r in read(base / "vlm_plan.json").get("kick_frames", [])}
    for t, f in frames.items():
        near = _near_ball(f)
        if near and t in kicks:
            pin(t, near[0][1], "触球候选", action_radius)
        if any(gk for _, _, gk in near):
            for gap, name, gk in near:
                if gk or gap < 0.4:
                    pin(t, name, "扑救或门前交叠", action_radius)
    for t, name, _ in ev.get("contacts", []):
        pin(t, name, "已标触球", action_radius)
    for start, end, name, _ in ev.get("occlusion_order", []):
        for t in range(start, end + 1):
            pin(t, name, "复查遮挡顺序", 1)
    for row in alerts(replay):
        pin(row["frame_id"], row["id"], row["reason"], radius)
    for row in prior_checks:
        if any(row[k] == "fix" for k in PARTS):
            pin(row["frame_id"], row["id"], "上轮仍需核查", radius)
            span = row["end"] - row["start"]
            if span <= 2 * radius:
                for t in range(row["start"], row["end"] + 1):
                    if row["id"] in available.get(t, ()):
                        focus[t].add(row["id"])
            else:
                step = max(1, span // 8)
                for t in sorted({row["start"], row["end"], *range(row["start"], row["end"] + 1, step)}):
                    if row["id"] in available.get(t, ()):
                        focus[t].add(row["id"])
        elif any(row[k] == "uncertain" for k in PARTS):
            pin(row["frame_id"], row["id"], "上轮仍需核查", min(radius, 2))
    for key in ("annotations", "silhouette_bounds"):
        for row in pose.get(key, []):
            pin(row["frame_id"], row["id"], "复查修订姿态", 1)
    for track in pose.get("head_orientations", []):
        keys = track["keyframes"]
        for t in range(keys[0][0], keys[-1][0] + 1):
            pin(t, track["id"], "复查头颈", 1)
    for row in pose.get("gait", []):
        for t in range(row["start"], row["end"] + 1):
            pin(t, row["id"], "复查步态", 1)
    return {t: sorted(names) for t, names in focus.items()}, events


def add_targets(pack, events):
    """Require a separate verdict when a source ID is reassigned or disappears."""
    brief = pack["brief"]
    cuts = set(brief.get("cuts", ()))
    groups = []
    last = {}
    for item in sorted(brief.get("pose_sequence", []), key=lambda row: (row["frame_id"], row["id"])):
        t, name = item["frame_id"], item["id"]
        actor = item.get("actor_id", name)
        prior_actor, times = last.get(name, (None, []))
        if actor != prior_actor or not times or t != times[-1] + 1 or t in cuts:
            times = []
            groups.append((name, times))
        times.append(t)
        last[name] = actor, times
    if not groups:
        return
    targets = []
    for name, times in groups:
        points = {}
        for t in sorted(times):
            for reason in events.get((t, name), ()):
                points.setdefault(reason, t)
        targets.append(
            {
                "id": name,
                "frame_id": next(iter(points.values()), times[len(times) // 2]),
                "start": min(times),
                "end": max(times),
                "attention": points,
            }
        )
    brief["pose_targets"] = targets
    brief["silhouette_offsets"] = OFFSETS


def _gait_edits(patch, target, previous):
    """Compare the effective per-frame controls, ignoring note and interval-boundary edits."""
    from .review_schema import _gait_key

    def controls(keys):
        arms, legs = set(), set()
        for start, end, actor, mode, *side in keys:
            if actor != target["id"]:
                continue
            for f in range(max(start, target["start"]), min(end, target["end"]) + 1):
                if mode in ("free", "free_arms"):
                    arms.add(f)
                if mode != "free_arms":
                    legs.add((f, mode, *side))
        return {"arms": arms, "legs": legs}

    before = {_gait_key(x) for x in previous.get("pose_review", {}).get("gait", [])}
    after = before.difference(map(tuple, patch.get("remove", {}).get("gait", [])))
    after.update(_gait_key(x) for x in patch.get("pose_review", {}).get("gait", []))
    if before == after:
        return set()
    old, new = controls(before), controls(after)
    return {part for part in old if old[part] != new[part]}


def _edited_parts(patch, target, previous):
    """Require matching evidence, including a real prior constraint for withdrawals."""
    from .review_schema import _KEYS

    name = target["id"]
    lo, hi = target["start"], target["end"]
    old = previous or {}
    remove = patch.get("remove", {})
    touched = _gait_edits(patch, target, old)
    joints = set()
    for key in (
        "head_orientations",
        "occlusion_order",
        "annotations",
        "silhouette_bounds",
    ):
        field = "evidence" if key == "occlusion_order" else "pose_review"
        prior = {_KEYS[key](r): r for r in old.get(field, {}).get(key, [])}
        changes = {_KEYS[key](r): r for r in patch.get(field, {}).get(key, [])}
        for idx in remove.get(key, []):
            if key == "silhouette_bounds":
                idx = (*idx[:3], tuple(idx[3]) if len(idx) == 4 else (0, 0, 0))
            if tuple(idx) in prior:
                changes.setdefault(tuple(idx), None)
        for idx, change in changes.items():
            before = prior.get(idx)
            if key in ("head_orientations", "occlusion_order"):
                a, b, actor = idx
                if actor != name or a > hi or b < lo:
                    continue
                if key == "head_orientations":
                    if (change or {}).get("keyframes") != (before or {}).get("keyframes"):
                        touched.add("head")
                elif change != before:
                    touched.add("occlusion")
                continue
            if idx[1] != name or not lo <= idx[0] <= hi:
                continue
            if key == "annotations":
                original = (before or {}).get("joints", {})
                if change is None:
                    joints.update(original)
                else:
                    joints.update(k for k, v in change["joints"].items() if v != original.get(k))
            elif (
                not change
                or not before
                or any(
                    change.get(k, before.get(k)) != before.get(k) for k in ("xyxy_px", "behind_pelvis_m")
                )
            ):
                touched.add("occlusion")
                joints.add(idx[2])
    for joint in joints:
        if joint.endswith(("Shoulder", "Collar", "Elbow", "Wrist")):
            touched.add("arms")
        if joint.endswith(("Hip", "Knee", "Ankle", "Toe")):
            touched.add("legs")
        if (
            joint.startswith("spine")
            or joint in ("pelvis", "neck")
            or joint.endswith(("Hip", "Shoulder", "Collar"))
        ):
            touched.add("torso")
    return touched


def checked_reply(raw, pack, source, *, previous=None, final=False, detail=False, mock=False):
    from .review_schema import _decode, validate_review

    reply = dict(_decode(raw, extra_fields=("pose_checks",)))
    checks = reply.pop("pose_checks", [])
    if final and reply:
        raise ValueError("Final verification accepts only pose_checks")
    patch = validate_review(reply, pack, source)
    if detail and patch["detail_frames"]:
        raise ValueError("Cannot request more detail_frames from a detail window")
    targets = {(r["frame_id"], r["id"]): r for r in pack["brief"].get("pose_targets", [])}
    if mock:
        return patch
    if not isinstance(checks, list):
        raise TypeError("Expected pose_checks array")
    for row in checks:
        if not isinstance(row, dict) or set(row) != {"frame_id", "id", *PARTS, "note"}:
            raise ValueError(
                "Expected pose_checks fields frame_id, id, head, torso, arms, legs, occlusion, note"
            )
        t, name = row["frame_id"], row["id"]
        if type(t) is not int or not isinstance(name, str) or (t, name) not in targets:
            raise ValueError("Use each pose_targets frame_id/id exactly once")
        target = targets.pop((t, name))
        if not isinstance(row["note"], str) or not row["note"].strip():
            raise ValueError("Describe source evidence or uncertainty for each pose check")
        if any(row[k] not in ("ok", "uncertain", "fix") for k in PARTS):
            raise ValueError("Use ok, uncertain or fix for each pose check")
        fixes = {k for k in PARTS if row[k] == "fix"}
        if not final and fixes:
            need_detail = any(target["start"] <= f <= target["end"] for f in patch["detail_frames"])
            missing = fixes - _edited_parts(patch, target, previous)
            if missing and not need_detail:
                raise ValueError(
                    f"Missing correction for {name} near {t}: {sorted(missing)}. Head direction needs head_orientations."
                )
    if targets:
        raise ValueError(f"Missing pose_checks for {list(targets)}")
    if checks:
        patch["pose_checks"] = checks
    return patch


def audit(packs, patches, source, mock):
    """Count what was actually shown, separately from model judgments and joint errors."""
    seen = set()
    missing = []
    checks = []
    for pack, patch in zip(packs, patches, strict=True):
        brief = pack["brief"]
        seen.update((r["frame_id"], r["id"]) for r in brief.get("pose_sequence", []))
        missing.extend(brief.get("unshown_targets", []))
        missing.extend(k for k in brief.get("unshown_gait", []) if k not in missing)
        targets = {(r["frame_id"], r["id"]): r for r in brief.get("pose_targets", [])}
        for row in patch.get("pose_checks", []):
            checks.append({**targets[row["frame_id"], row["id"]], **row})
    visible = {f["frameId"] for f in source["frames"] if any(p.get("box") for p in f["players"])}
    shown = {t for t, _ in seen}
    gaps = sorted(visible - shown)
    fixes = sum(any(r[k] == "fix" for k in PARTS) for r in checks)
    unclear = sum(any(r[k] == "uncertain" for k in PARTS) for r in checks)
    if mock:
        status = "not_reviewed"
    elif fixes or missing or gaps:
        status = "needs_review"
    elif not checks:
        status = "not_reviewed"
    elif unclear:
        status = "uncertain"
    else:
        status = "passed"
    return {
        "status": status,
        "visible_frames": len(visible),
        "presented_frames": len(shown),
        "actor_frames": len(seen),
        "missing_frames": gaps,
        "missing_targets": missing,
        "needs_fix": fixes,
        "uncertain": unclear,
        "checks": checks,
    }
