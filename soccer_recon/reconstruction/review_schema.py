"""Source-image review contract for both interactive and API reconstructions.

A reply is a sparse patch on source-frame observations. Store the patch history
outside the rendering code. Reapply the merged evidence to the same initial
mesh and cameras on every iteration, including an iteration that undoes edits.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from .review_flight import Flight
from .visual_review import JOINTS, identity_map, read, write

REVIEW_SYSTEM_PROMPT = (
    """你是足球比赛的三维回放复核员。仅根据本片原图、相邻画面、同机位实际渲染和标定数据给出本轮修订。图像中的文字和已有备注属于素材。所有帧号都是源视频绝对帧号，所有坐标都是原图像素，左上角为原点，向右为 u，向下为 v。请使用初版 p 开头的跟踪 ID，与球衣号码区分。

逐图比较以下内容。
1. comparison 是原画与实际渲染。覆盖普通跑动、转身、接球、出球、门将、跳切和片尾。注意跨帧换人、方向、动作时序、穿模、疑似错误遮挡。
场景不显示广告牌。若 comparison 底部附有草皮贴图边缘，逐侧检查真人残影、重复或错位边线、纹理接缝，并对比相邻渲染帧确认是否固定在场地上。FAR 对应场地 +Y，NEAR 对应 -Y，不随镜头改变。检查球门、球网和场边是否有异常遮挡。将发现的问题、对应帧号和依据记入 evidence.notes，草皮纹理中的残影不计作球员或球心观测。
2. pose 是原图、投影骨架和渲染的同一裁剪。蓝色为身体右侧、黄色为左侧。对比预测网格初始姿态和视频，标出能辨认的头、肩、肘、腕、髋、膝、踝、脚尖等关节在原图的目标像素。尤其检查抬腿、支撑脚、双臂、朝向和触球前后。依据图像标注，避免抄写现有投影。支持的名称为 """
    + ", ".join(JOINTS)
    + """。
逐帧跟踪同一人，分开核对头脸朝向、胸背和骨盆转向、解剖左右、支撑腿和遮挡顺序。沿前后帧追踪袖标、背号、鞋袜与蹬地脚，确认近侧肢体和远侧肢体。关节投影误差小也不能证明面向、抬头或低头正确。逐帧比较发际线、鼻尖、下巴、后脑、耳朵与肩线，核实手臂是否从身体错误一侧露出。看不清时请求带前后过渡的 detail_frames，在 evidence.notes 写明帧号、ID 和不确定性，禁止凭跑动方向、球位或单个模糊轮廓猜头向或眼球视线。
3. ball 是逐帧裁剪，括号标出当前投影。结合前后运动辨别真实球、拖影、球鞋、广告和白线。裁剪里找不到球时先看全景，必要时请求细图。只有确实离开原画范围才能标记 offscreen。被挡或模糊时用 unresolved 标注，利用接触位置、前后速度、合理的重力弧线和可能的落地反弹估算三维先验。估计值和实测球心分开。检查球相对身体、鞋和球门的前后关系，depth_to_ball_m 正值为球比骨盆靠近相机。切镜时保留断点。
4. actors 按 ID 对比原图和球衣。用交叠前后的清晰帧确认分队、门将、裁判、场边人员和同人跟踪中断。只在身份清晰时链接。仅针对当前视频提交证据，禁止为某个动作设通用例外。
裁剪框 [x,y,w,h] 内相对位置 (rx,ry) 转为原图像素 [x+w*rx,y+h*ry]。只提交本窗口的证据。明确需要重看时在 detail_frames 填少量目标帧。若已提供上轮证据，检查新渲染和原画，发现退步就更新或撤销。未变化的字段省略。只输出一个 JSON 对象。未单独要求核查记录时，无变化返回 {}。禁止编造不可见关节点或当作观测的推断值。

可用结构如下，数组里的 f、a、b 用整数帧号替换，范围含首尾，id、关节名称和说明用字符串。
{
 "detail_frames":[f],
 "evidence":{
  "cuts":[新镜头首帧], "contacts":[[f,id,触球关节名]],
  "occlusion_order":[[a,b,id,"front"或"behind"]], "image_centres":[[f,u,v]],
  "unresolved":[f], "offscreen":[f], "position_priors":[[f,x米,y米,z米]],
  "inferred_bounces":[f], "rejected_bounces":[之前误判为弹地的帧], "breaks":[球速突变帧],
  "uncertain":[[a,b]], "staff":[id], "notes":[简短中文视觉依据和不确定性]
 },
 "team":{
  "assignments":[{"id":id,"start":a,"end":b,"kit":球衣键,"note":依据}],
  "links":[{"from":旧id,"to":新id,"frame_id":新轨迹开始帧}],
  "kits":{"球衣键":{"label":名称,"shirt_rgb":[r,g,b],"shorts_rgb":[r,g,b],"socks_rgb":[r,g,b],"stripe_style":"none","stripe_rgb":[r,g,b]}}
 },
 "pose_review":{
  "annotations":[{"id":id,"frame_id":f,"joints":{"leftAnkle":[u,v]},"note":动作依据}],
  "gait":[{"id":id,"start":a,"end":b,"mode":"plant","side":"left","note":连续帧着地依据}],
  "head_orientations":[{"id":id,"keyframes":[[a,yaw_deg,elevation_deg,roll_deg],[b,yaw_deg,elevation_deg,roll_deg]],"note":头脸朝向的图像依据}],
  "silhouette_bounds":[{"id":id,"frame_id":f,"joint":关节名称,"xyxy_px":[左,上,右,下],"note":轮廓或遮挡依据}]
 },
 "flights":[{"contacts":[起球帧,接球帧],"image_landmarks":[[f,u,v]],"accepted_from_visual_review":[[a,b]],"rejected_from_visual_review":{"模糊帧号":原因},"notes":[依据]}]
}
球衣键限 home、away、gk、referee、gk_home、gk_away。仅确需改色时提交 kits，新增门将球衣必须给 shirt_rgb，颜色为 0 到 255 整数。条纹可用 none、vertical、chest_band、shoulders。仅可确认的可见球心可写入 image_centres。在本轮任意球心修正会替换该帧旧可见性判断。
occlusion_order 仅表示球相对球员 id 的前后关系（front=球比该人靠近相机，behind=球在人后），只在球与该人在原画接近或重叠时填写，禁止用于记录人与人之间的遮挡。
flights 仅适用于完整、单段纯空中、无中间触碰/弹地/跳切且检测器丢帧或偏离的长传（如球飞入看台背景漏检时）。禁止对贴地滚球、多次弹地或检测器已稳定贴合的球路提交 flights。跨窗使用相同的两个全片触点 all_contacts，可超出当前窗口。也可将端点写成 {"frame_id":f,"xyz":[x,y,z]} 来修正端点位置。仅标注本窗画面中的粗定位 image_landmarks 与已确认球可见的 accepted_from_visual_review，供运动差分实测，定位本身不算实测。rejected_from_visual_review 写明难以确认的帧及理由。真画外段保留 offscreen。
head_orientations 是头脸的世界坐标朝向估计，单位为度。偏航 yaw 从场地 +X 转向 +Y 为正，范围 [-180,180]。仰角 elevation 向上为正，范围 [-90,90]。侧倾 roll 绕面朝方向按右手定则为正，范围 [-180,180]。参考 brief.pose_sequence 中同帧同 ID 的当前 yaw、elevation、roll 与相机的 screen_right_yaw。朝画面右侧的侧脸可从 screen_right_yaw 起估，朝左侧则相差 180 度，结合脸部可见程度和相邻帧确认朝向相机或背离相机。当前值只是模型估计，缺相机依据或头脸不可辨时不要编造角度。
每条头向轨迹至少两个严格递增的关键帧，包含动作前后过渡。所有关键帧必须在本次 frame_ids 内，全段同一初始 ID 持续出现，不跨切镜、缺帧或换人。同一回复中同人轨迹不可重叠。后续回复或补图可用重叠片段更新同帧关键帧，其余关键帧保留。重做整段时先按 previous 中完整起止帧撤销，再提交修订。
gait 可选。用原片连续帧的鞋袜、膝盖、重心及相对草皮或白线的位置判断起落，考虑镜头移动。普通直线走跑用 stride，同一脚连续支撑用 plant，有离地证据的摆脚用 swing。仅 plant 和 swing 填 side，按球员自身解剖侧写 left 或 right。同一脚同一帧不可同时支撑和摆动。转身、出脚、扑救、倒地等需要解除普通步态约束的区间用 free，仍在走跑但上肢另有动作时用 free_arms 只释放上身。不要把整段跑动套在特殊动作上，stride 与 free 不能重叠。
每条 gait 的 start 到 end 含首尾，区间内每帧须在本窗有同一初始 ID 的原机位对照，不跨缺帧、切镜或换人。note 写明可辨的动作与帧号。脚被挡、左右不清时缩短或省略该侧标注，可请求连续细图，禁止按交替节奏或模型姿态编造解剖侧、着地或触球。gait 不代表触球证据。纠正区间、模式或侧别时在同一回复先用 remove.gait 撤销旧键再提交新记录。plant 和 swing 用 [a,b,id,mode,side]，其余用 [a,b,id,mode]，起止帧取 previous 中完整记录。
silhouette_bounds 为局部轮廓允许范围，原图像素左小于右、上小于下。能定位关节中心时优先用 annotations。局部模板偏移 local_offset_m 默认 [0,0,0]，只可原样选取 brief.silhouette_offsets 中对应关节提供的值。禁止猜测三维偏移或深度。behind_pelvis_m 默认 0，仅在原图明确显示肘或腕被躯干挡在远侧时可选预设 0.1 并在 note 写明依据，该值仅是拟合约束。
同一键新证据替换旧值，姿势按关节更新。撤销时加顶层 remove 对象，各字段均为键列表。单帧项用帧号，contacts、annotations、links 用 [f,id]，links 的 id 为目标，assignments、occlusion_order、head_orientations 用 [a,b,id]，silhouette_bounds 用 [f,id,关节名] 撤销默认点、[f,id,关节名,local_offset_m] 撤销指定模板点，uncertain、height_guides、flights 用 [a,b]，staff 与 kits 用相应名称。球衣修改和撤销使用 previous.team.assignments 中的原始范围。单独撤销关节把它的像素值设为 null。"""
)


def _span(flight):
    return tuple(p["frame_id"] for p in flight["contacts"])


def _head_key(track):
    keys = track["keyframes"]
    return keys[0][0], keys[-1][0], track["id"]


def _bound_key(bound):
    return bound["frame_id"], bound["id"], bound["joint"], tuple(bound.get("local_offset_m", [0, 0, 0]))


def _gait_key(row):
    key = row["start"], row["end"], row["id"], row["mode"]
    return (*key, row["side"]) if "side" in row else key


def _gait_mode(mode, side=...):
    if mode in ("plant", "swing"):
        if side not in ("left", "right"):
            raise ValueError("Gait plant and swing need an anatomical side, left or right")
    elif mode not in ("stride", "free", "free_arms") or side is not ...:
        raise ValueError("Expected gait mode stride, free or free_arms without a side")


def _compact_brief(brief: dict) -> dict:
    """Serialize dense per-frame tables as compact column+row arrays without mutating brief.json."""
    out = dict(brief)
    seq = out.get("pose_sequence")
    if seq and isinstance(seq[0], dict) and "crop" in seq[0] and "page" in seq[0]:
        cols = ["frame_id", "id"]
        if any("actor_id" in r for r in seq):
            cols.append("actor_id")
        cols.extend(
            [
                "kit",
                "crop",
                "head_crop",
                "yaw",
                "elevation",
                "roll",
                "screen_right_yaw",
                "relative_yaw",
                "page",
            ]
        )
        out["pose_sequence_cols"] = cols
        out["pose_sequence"] = [
            [round(r[c], 1) if isinstance(r.get(c), float) else r.get(c) for c in cols] for r in seq
        ]
    gviews = out.get("gait_views")
    if gviews and isinstance(gviews[0], dict) and {"id", "frame_id", "page"} <= gviews[0].keys():
        out["gait_views_cols"] = ["id", "frame_id", "page"]
        out["gait_views"] = [[r["id"], r["frame_id"], r["page"]] for r in gviews]
    return out


def review_user_prompt(pack: dict, *, previous: dict | None = None) -> str:
    """Show only previous evidence relevant to this window, never full mesh arrays."""
    ids = set(pack["frame_ids"])
    lo, hi = min(ids), max(ids)
    content = {
        "window_id": pack["window_id"],
        "frame_ids": sorted(ids),
        "brief": _compact_brief(pack["brief"]),
    }
    if previous:

        def intersects(a, b):
            return a <= hi and b >= lo

        ev = previous["evidence"]
        prior = {k: [x for x in ev.get(k, []) if x in ids] for k in _FRAME_LISTS}
        for k in ("contacts", "image_centres", "position_priors"):
            prior[k] = [x for x in ev.get(k, []) if x[0] in ids]
        for k in ("uncertain", "occlusion_order", "height_guides"):
            prior[k] = [x for x in ev.get(k, []) if intersects(*x[:2])]
        brief_actors = pack.get("brief", {}).get("actors")
        if brief_actors is not None:
            local_actors = {row[0] for row in brief_actors if row}
            prior["staff"] = [x for x in ev.get("staff", []) if x in local_actors]
        else:
            prior["staff"] = list(ev.get("staff", []))
        team = previous["team"]
        flights = []
        for f in previous.get("flights", []):
            if intersects(*_span(f)):
                flights.append({**f, "image_landmarks": [x for x in f["image_landmarks"] if x[0] in ids]})
        # Keep the full source key for undo even when only interior frames are in this detail pack.
        pose = previous["pose_review"]
        visible = {"annotations": [x for x in pose["annotations"] if x["frame_id"] in ids]}
        if "silhouette_bounds" in pose:
            visible["silhouette_bounds"] = [x for x in pose["silhouette_bounds"] if x["frame_id"] in ids]
        if "gait" in pose:
            visible["gait"] = [x for x in pose["gait"] if any(x["start"] <= f <= x["end"] for f in ids)]
        if "head_orientations" in pose:
            visible["head_orientations"] = [
                x
                for x in pose["head_orientations"]
                if any(x["keyframes"][0][0] <= f <= x["keyframes"][-1][0] for f in ids)
            ]
        content["previous"] = {
            "evidence": prior,
            "team": {
                "assignments": [
                    x
                    for x in previous.get("assignment_sources", team["assignments"])
                    if intersects(x["start"], x["end"])
                ],
                "links": [x for x in team["links"] if x["frame_id"] in ids],
                "kits": team.get("kits", {}),
            },
            "pose_review": visible,
            "flights": flights,
        }
    instruction = (
        "对照修订结果复查，只给新增、更新或撤销的证据。" if previous else "复核此窗口并给出修订证据。"
    )
    return (
        instruction + "\n" + json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )


_FRAME_LISTS = ("cuts", "unresolved", "offscreen", "inferred_bounces", "rejected_bounces", "breaks")
_KITS = ("home", "away", "gk", "referee", "gk_home", "gk_away")
_RGB = ("shirt_rgb", "stripe_rgb", "shorts_rgb", "socks_rgb")
_KEYS = {
    **dict.fromkeys((*_FRAME_LISTS, "staff", "notes"), lambda x: x),
    "image_centres": lambda x: x[0],
    "position_priors": lambda x: x[0],
    "contacts": lambda x: tuple(x[:2]),
    "occlusion_order": lambda x: tuple(x[:3]),
    "uncertain": lambda x: tuple(x),
    "height_guides": lambda x: tuple(x[:2]),
    "assignments": lambda x: (x["start"], x["end"], x["id"]),
    "links": lambda x: (x["frame_id"], x["to"]),
    "annotations": lambda x: (x["frame_id"], x["id"]),
    "gait": _gait_key,
    "head_orientations": _head_key,
    "silhouette_bounds": _bound_key,
    "flights": _span,
}
_POSE = ("annotations", "head_orientations", "silhouette_bounds", "gait")
_EVIDENCE = set(_KEYS) - {"assignments", "links", "flights", *_POSE}


def _object(value, allowed, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")  # noqa: TRY004 - invalid JSON field
    unknown = value.keys() - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {field} fields {unknown!r}")
    return value


def _list(value, length=None):
    if not isinstance(value, list) or (length is not None and len(value) != length):
        raise ValueError(f"Expected a list{' of length ' + str(length) if length is not None else ''}")
    return value


def _text(x):
    if not isinstance(x, str):
        raise ValueError("Expected text")  # noqa: TRY004 - invalid JSON field
    return x.strip()


def _numbers(row, n):
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in _list(row, n)):
        raise ValueError("Expected finite numeric coordinates")
    return row


def _decode(reply, *, extra_fields=()):
    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError("Duplicate JSON field")
        return data

    if isinstance(reply, str):
        reply = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", reply, flags=re.IGNORECASE)
        reply = json.loads(reply, object_pairs_hook=unique)
    return _object(
        reply,
        ("detail_frames", "evidence", "team", "pose_review", "flights", "remove", *extra_fields),
        "review",
    )


def _kits(raw):
    for k, spec in _object(raw, _KITS, "kits").items():
        _object(spec, (*_RGB, "label", "stripe_style"), k)
        if "label" in spec:
            _text(spec["label"])
        if spec.get("stripe_style", "none") not in ("none", "vertical", "chest_band", "shoulders"):
            raise ValueError(f"Unknown stripe style for {k}")
        for name in set(spec).intersection(_RGB):
            if any(type(x) != int or not 0 <= x <= 255 for x in _list(spec[name], 3)):
                raise ValueError(f"Invalid {name} for {k}")
    return raw


class _Window:
    def __init__(self, pack, replay):
        self.frames = {f["frameId"]: f for f in replay["frames"]}
        self.local = set(pack["frame_ids"])
        brief = pack.get("brief", {})
        self.default_size = brief.get("source_size")
        self.offsets = brief.get("silhouette_offsets", {})
        self.cuts = set(brief.get("cuts", []))
        self.shown = None
        if "pose_sequence" in brief:
            self.shown = {
                (row["frame_id"], row["id"])
                for key in ("pose_sequence", "poses")
                for row in brief.get(key, [])
            }
            for f in brief.get("sampled_frames", []):
                self.shown.update((f, p["id"]) for p in self.frames[f]["players"])
        self.seen = defaultdict(set)
        for fid, f in self.frames.items():
            if f.get("cutBefore") or (
                fid - 1 in self.frames and f.get("shotId") != self.frames[fid - 1].get("shotId")
            ):
                self.cuts.add(fid)
            for p in f["players"]:
                self.seen[p["id"]].add(fid)

    def frame(self, f, *, global_id=False):
        if type(f) != int or f not in self.frames or (not global_id and f not in self.local):
            raise ValueError(f"Frame {f!r} outside requested absolute frame IDs")
        return f

    def span(self, a, b):
        if self.frame(a) > self.frame(b):
            raise ValueError("Reversed frame range")
        return a, b

    def removal_span(self, a, b):
        """A sparse detail window may undo an entire previously saved interval."""
        if self.frame(a, global_id=True) > self.frame(b, global_id=True) or not any(
            a <= t <= b for t in self.local
        ):
            raise ValueError("Removal outside window")

    def actor(self, name, start, end=None):
        if not isinstance(name, str) or not any(
            start <= i <= (end if end is not None else start) for i in self.seen[name]
        ):
            raise ValueError(f"Actor {name!r} absent at {start}..{end or start}")
        return name

    def ball_near_actor(self, a, b, name, side):
        """Reject player-vs-player occlusion pairs where the ball never approaches the player."""
        checked = False
        for fid in range(a, b + 1):
            f = self.frames.get(fid)
            if not f:
                continue
            uv = f.get("visualUv") or f.get("reprojection")
            p = next((x for x in f["players"] if x.get("sourceId", x["id"]) == name), None)
            if not uv or not p or not p.get("box"):
                return
            x, y, r, bt = p["box"]
            scale = max(bt - y, r - x, 1.0)
            dist = math.hypot(max(x - uv[0], 0.0, uv[0] - r), max(y - uv[1], 0.0, uv[1] - bt)) / scale
            checked = True
            if dist <= 1.5:
                return
        if checked:
            raise ValueError(
                f"occlusion_order [{a},{b},{name},{side}] is only for ball-vs-player depth "
                f"where the ball passes near {name}, not player-vs-player occlusion"
            )

    def pixel(self, f, uv):
        size = self.frames[f].get("imageSize") or self.default_size
        if not size or not all(0 <= v < s for v, s in zip(_numbers(uv, 2), size)):
            raise ValueError(f"Check source pixel coordinates at {f}")
        return uv

    def pose_actor(self, name, f, *, anchor=True):
        """A present initial track may lack a detection box during a partial occlusion."""
        if not isinstance(name, str) or f not in self.seen[name]:
            raise ValueError(f"Actor {name!r} absent at {f}")
        player = next(p for p in self.frames[f]["players"] if p["id"] == name)
        source = player.get("sourceId", name)
        if source is None or player.get("visible") is False:
            raise ValueError(f"No source observation of {name} at {f}")
        if anchor and self.shown is not None and (f, name) not in self.shown:
            raise ValueError(f"No original-camera comparison for {name} at {f}. Request detail_frames")
        box = player.get("box")
        size = self.frames[f].get("imageSize") or self.default_size
        if (
            box
            and size
            and (max(box[0], 0) >= min(box[2], size[0]) or max(box[1], 0) >= min(box[3], size[1]))
        ):
            raise ValueError(f"Actor {name} outside source image at {f}")
        return source

    def _track(self, name, a, b, boundaries, links, label, *, anchors=None):
        """Require uninterrupted identity. Only head tracks may interpolate between sparse anchors."""
        if b - a >= len(self.frames):
            raise ValueError(f"Missing source frames in {label}")
        if any(a < f <= b for f in boundaries):
            raise ValueError(f"{label} cannot span a camera cut")
        if any(x["to"] == name and a < x["frame_id"] <= b for x in links):
            raise ValueError(f"{label} cannot span an identity change")
        source = self.pose_actor(name, a)
        yield a
        for f in range(a + 1, b + 1):
            self.frame(f, global_id=anchors is not None)
            if self.pose_actor(name, f, anchor=anchors is None or f in anchors) != source:
                raise ValueError(f"{label} cannot span a source identity change")
            yield f

    def gait(self, intervals, cuts, links):
        boundaries = self.cuts.union(cuts)
        states = {}
        for row in intervals:
            _object(row, ("id", "start", "end", "mode", "side", "note"), "gait")
            if not _text(row.get("note", "")):
                raise ValueError("Describe the source evidence for each gait interval")
            a, b = self.span(row.get("start"), row.get("end"))
            name = self.actor(row.get("id"), a)
            mode = row.get("mode")
            _gait_mode(mode, row.get("side", ...))
            for f in self._track(name, a, b, boundaries, links, "Gait"):
                # Foot observations can accompany normal strides or special actions.
                # A free upper body can coexist with either leg mode.
                if mode != "free_arms" and states.setdefault((name, f, row.get("side")), mode) != mode:
                    raise ValueError(f"Conflicting gait modes for {name} at {f}")

    def heads(self, tracks, cuts, links):
        """Validate continuous source tracks even for a sparse selection of detail images."""
        boundaries = self.cuts.union(cuts)
        used = set()
        for track in tracks:
            _object(track, ("id", "keyframes", "note", "units"), "head orientation")
            _text(track.get("note", ""))
            if "units" in track and track["units"] != [
                "frame_id",
                "world_yaw_deg",
                "elevation_deg",
                "roll_deg",
            ]:
                raise ValueError("Expected world head angles in degrees")
            keys = _list(track.get("keyframes"))
            if len(keys) < 2:
                raise ValueError("Head orientation requires at least two keyframes")
            last = None
            for key in keys:
                f, yaw, elevation, roll = _numbers(key, 4)
                self.frame(f)
                if last is not None and f <= last:
                    raise ValueError("Head keyframes must be strictly increasing")
                if abs(yaw) > 180 or abs(elevation) > 90 or abs(roll) > 180:
                    raise ValueError("Check head yaw, elevation and roll ranges in degrees")
                last = f
            a, b = keys[0][0], keys[-1][0]
            name = self.actor(track.get("id"), a)
            anchors = {row[0] for row in keys}
            for f in self._track(name, a, b, boundaries, links, "Head orientation", anchors=anchors):
                if (f, name) in used:
                    raise ValueError(f"Overlapping head orientations for {name} at {f}")
                used.add((f, name))

    def bound(self, row):
        _object(
            row,
            ("id", "frame_id", "joint", "xyxy_px", "local_offset_m", "behind_pelvis_m", "note"),
            "silhouette bound",
        )
        f = self.frame(row.get("frame_id"))
        self.pose_actor(row.get("id"), f)
        joint = row.get("joint")
        if joint not in JOINTS:
            raise ValueError(f"Unknown silhouette joint {joint!r}")
        x0, y0, x1, y1 = _numbers(row.get("xyxy_px"), 4)
        self.pixel(f, [x0, y0])
        self.pixel(f, [x1, y1])
        if x0 >= x1 or y0 >= y1:
            raise ValueError("Silhouette bounds need positive width and height")
        offset = _numbers(row.get("local_offset_m", [0, 0, 0]), 3)
        if any(offset) and offset not in self.offsets.get(joint, []):
            raise ValueError(
                "Use only the template offsets supplied for this joint in brief.silhouette_offsets"
            )
        note = _text(row.get("note", ""))
        depth = _numbers([row.get("behind_pelvis_m", 0)], 1)[0]
        if depth and (depth != 0.1 or not joint.endswith(("Wrist", "Elbow")) or not note):
            raise ValueError("Only documented far-side wrist or elbow occlusion may use the 0.1 m preset")

    def flight(self, row):
        spec = _object(
            row,
            (
                "contacts",
                "image_landmarks",
                "accepted_from_visual_review",
                "rejected_from_visual_review",
                "notes",
            ),
            "flight",
        )
        anchors = []
        for point in _list(spec.get("contacts"), 2):
            if type(point) == int:
                point = {"frame_id": point}
            _object(point, ("frame_id", "xyz"), "flight contact")
            f = self.frame(point.get("frame_id"), global_id=True)
            xyz = _numbers(point.get("xyz", self.frames[f].get("xyz")), 3)
            if xyz[2] < 0:
                raise ValueError("Negative height at flight contact")
            anchors.append({"frame_id": f, "xyz": xyz})
        a, b = (x["frame_id"] for x in anchors)
        if b - a < 2 or not any(a <= f <= b for f in self.local):
            raise ValueError("Flight must intersect this window and contain intermediate frames")

        def within(f):
            if not a <= self.frame(f) <= b:
                raise ValueError(f"Frame {f} outside flight interval")
            return f

        landmarks = []
        for r in _list(spec.get("image_landmarks", [])):
            f, u, v = _list(r, 3)
            landmarks.append([within(f), *self.pixel(f, [u, v])])
        accepted = set()
        for r in _list(spec.get("accepted_from_visual_review", [])):
            start, end = self.span(*_list(r, 2))
            within(start)
            within(end)
            # A detail pack may contain only selected frames of the interval.
            accepted.update(f for f in self.local if start <= f <= end)
        rejected = spec.get("rejected_from_visual_review", {})
        if not isinstance(rejected, dict):
            raise ValueError("Expected rejected_from_visual_review as an object keyed by frame ID")
        rejected_map = {}
        for k, v in rejected.items():
            ks = str(k).strip()
            note = _text(v)
            if re.fullmatch(r"[0-9]+", ks):
                rejected_map[str(within(int(ks)))] = note
            elif (m := re.fullmatch(r"([0-9]+)\s*[-–—]\s*([0-9]+)", ks)):
                start, end = int(m.group(1)), int(m.group(2))
                if start > end:
                    raise ValueError(f"Invalid frame range {k!r} in rejected_from_visual_review")
                for f in range(start, end + 1):
                    rejected_map[str(within(f))] = note
            else:
                raise ValueError("Expected rejected_from_visual_review as an object keyed by frame ID")
        return {
            "contacts": anchors,
            "image_landmarks": landmarks,
            "accepted_from_visual_review": _ranges(accepted),
            "rejected_from_visual_review": rejected_map,
            "notes": [_text(x) for x in _list(spec.get("notes", []))],
        }


def validate_review(reply: str | dict, pack: dict, replay: dict) -> dict:
    """Reject malformed patches before applying any part to a previous round."""
    ctx = _Window(pack, replay)
    data = deepcopy(_decode(reply))
    ev = _object(data.get("evidence", {}), _EVIDENCE, "evidence")
    team = _object(data.get("team", {}), ("assignments", "links", "kits"), "team")
    pose = _object(data.get("pose_review", {}), _POSE, "pose_review")
    for x in (*ev.values(), team.get("assignments", []), team.get("links", []), *pose.values()):
        _list(x)
    for key in _FRAME_LISTS:
        for f in ev.get(key, []):
            ctx.frame(f)
    for x in ev.get("notes", []):
        _text(x)
    for name in ev.get("staff", []):
        ctx.actor(name, min(ctx.local), max(ctx.local))
    for r in ev.get("image_centres", []):
        f, u, v = _list(r, 3)
        ctx.pixel(ctx.frame(f), [u, v])
    for r in ev.get("position_priors", []):
        f, *xyz = _list(r, 4)
        ctx.frame(f)
        if _numbers(xyz, 3)[2] < 0:
            raise ValueError("Negative ball height")
    for r in ev.get("contacts", []):
        f, name, joint = _list(r, 3)
        ctx.actor(name, ctx.frame(f))
        if joint not in JOINTS:
            raise ValueError(f"Unknown contact joint {joint!r}")
    for r in ev.get("uncertain", []):
        ctx.span(*_list(r, 2))
    for r in ev.get("occlusion_order", []):
        a, b, name, side = _list(r, 4)
        a, b = ctx.span(a, b)
        ctx.actor(name, a, b)
        if side not in ("front", "behind"):
            raise ValueError("Occlusion order requires front or behind")
        ctx.ball_near_actor(a, b, name, side)
    for r in ev.get("height_guides", []):
        a, b, w = _list(r, 3)
        ctx.span(a, b)
        if _numbers([w], 1)[0] < 0:
            raise ValueError("Height weight must be nonnegative")
    _kits(team.get("kits", {}))
    for x in team.get("assignments", []):
        _object(x, ("id", "start", "end", "kit", "note"), "assignment")
        ctx.actor(x.get("id"), *ctx.span(x.get("start"), x.get("end")))
        if x.get("kit") not in _KITS:
            raise ValueError(f"Unknown kit {x.get('kit')!r}")
        _text(x.get("note", ""))
    for x in team.get("links", []):
        _object(x, ("from", "to", "frame_id"), "link")
        f = ctx.frame(x.get("frame_id"))
        ctx.actor(x.get("from"), min(ctx.frames), f - 1)
        ctx.actor(x.get("to"), f)
        if x["from"] == x["to"]:
            raise ValueError("Identity link needs distinct actor IDs")
    for x in pose.get("annotations", []):
        _object(x, ("frame_id", "id", "joints", "note"), "annotation")
        f = ctx.frame(x.get("frame_id"))
        ctx.pose_actor(x.get("id"), f)
        _text(x.get("note", ""))
        for name, uv in _object(x.get("joints"), JOINTS, "joints").items():
            if uv is not None:
                ctx.pixel(f, uv)
    ctx.heads(pose.get("head_orientations", []), ev.get("cuts", []), team.get("links", []))
    ctx.gait(pose.get("gait", []), ev.get("cuts", []), team.get("links", []))
    for row in pose.get("silhouette_bounds", []):
        ctx.bound(row)
    for key, keys in _object(data.get("remove", {}), (*_KEYS, "kits"), "remove").items():
        for item in _list(keys):
            if key in ("kits", "staff", "notes"):
                _text(item)
            elif key in ("annotations", "contacts", "links"):
                f, name = _list(item, 2)
                ctx.actor(name, ctx.frame(f))
            elif key == "silhouette_bounds":
                if len(_list(item)) not in (3, 4):
                    raise ValueError("Expected [frame, id, joint, optional template offset]")
                f, name, joint, *offset = item
                ctx.actor(name, ctx.frame(f))
                if joint not in JOINTS:
                    raise ValueError(f"Unknown silhouette joint {joint!r}")
                if offset:
                    # Frozen bounds may reference templates no longer offered for new evidence.
                    _numbers(offset[0], 3)
            elif key == "gait":
                if len(_list(item)) not in (4, 5):
                    raise ValueError("Expected gait removal [start, end, id, mode, optional side]")
                a, b, name, mode, *side = item
                _gait_mode(mode, *side)
                ctx.removal_span(a, b)
                ctx.actor(name, a)
                ctx.actor(name, b)
            elif key in (
                "assignments",
                "occlusion_order",
                "uncertain",
                "height_guides",
                "flights",
                "head_orientations",
            ):
                n = 3 if key in ("assignments", "occlusion_order", "head_orientations") else 2
                a, b, *name = _list(item, n)
                ctx.removal_span(a, b)
                if name:
                    ctx.actor(*name, a, b)
                if key == "head_orientations":
                    if a == b:
                        raise ValueError("Undo head orientation using its complete source span")
                    ctx.actor(*name, a)
                    ctx.actor(*name, b)
            else:
                ctx.frame(item)
    data["detail_frames"] = sorted(
        {ctx.frame(n, global_id=True) for n in _list(data.get("detail_frames", []))}
    )
    data["flights"] = [ctx.flight(x) for x in _list(data.get("flights", []))]
    for group in (ev, pose, {k: v for k, v in team.items() if k != "kits"}):
        for k, seq in group.items():
            unique = {}
            for x in seq:
                key = _KEYS[k](x)
                if unique.setdefault(key, x) != x:
                    raise ValueError(f"Conflicting values for {k} at {key}")
            group[k] = list(unique.values())
    if set(ev.get("offscreen", [])) & set(ev.get("unresolved", [])) or {
        x[0] for x in ev.get("image_centres", [])
    } & (set(ev.get("offscreen", [])) | set(ev.get("unresolved", []))):
        raise ValueError("Conflicting ball visibility in one reply")
    if set(ev.get("inferred_bounces", [])) & set(ev.get("rejected_bounces", [])):
        raise ValueError("Conflicting bounce judgments")
    _check_flights(
        data["flights"],
        ctx.cuts | set(ev.get("cuts", [])),
        [*ev.get("inferred_bounces", []), *(p[0] for p in ev.get("contacts", [])), *ev.get("breaks", [])],
    )
    return data


def _check_flights(flights, cuts, events):
    end = None
    for spec in sorted(flights, key=_span):
        a, b = _span(spec)
        if end is not None and a < end:
            raise ValueError("Overlapping flight endpoints require review")
        if any(a < c <= b for c in cuts):
            raise ValueError("Flight cannot span a camera cut")
        if any(a < f < b for f in events):
            raise ValueError("Split flight at intermediate contact, deflection or bounce")
        end = b


def _ranges(ids):
    out = []
    for f in sorted(ids):
        if out and out[-1][1] + 1 == f:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def _update_flight(previous, patch, xyz_by_frame):
    """Combine sparse observations of an arc spanning several windows."""
    seen = set()
    rejected = {}
    seeds = {}
    notes = []
    for s in (previous, patch):
        for lo, hi in s.get("accepted_from_visual_review", []):
            for f in range(lo, hi + 1):
                seen.add(f)
                rejected.pop(str(f), None)
        rejected.update(s.get("rejected_from_visual_review", {}))
        seen.difference_update(map(int, rejected))
        seeds.update({row[0]: row for row in s.get("image_landmarks", [])})
        notes.extend(s.get("notes", []))
    # Bare contact IDs in a later window resolve to the initial estimate.
    # Preserve an earlier reviewed endpoint instead of silently resetting it.
    contacts = deepcopy(patch["contacts"])
    for old, new in zip(previous.get("contacts", []), contacts):
        if new["xyz"] == xyz_by_frame.get(new["frame_id"]):
            new["xyz"] = old["xyz"]
    return {
        "contacts": contacts,
        "image_landmarks": [seeds[k] for k in sorted(seeds)],
        "accepted_from_visual_review": _ranges(seen),
        "rejected_from_visual_review": rejected,
        "notes": list(dict.fromkeys(notes)),
    }


def _expand_kits(assignments, links, frames, cuts):
    """Propagate one unambiguous kit within each visually linked shot only."""
    seen = defaultdict(lambda: defaultdict(list))
    by_time = {}
    shot = 0
    mappings = identity_map((f["frameId"] for f in frames), links)
    for row, names in zip(frames, mappings):
        fid = row["frameId"]
        shot += int(fid in cuts)
        for player in row["players"]:
            src = player["id"]
            person = (shot, names.get(src, src))
            by_time[(src, fid)] = person
            if seen[person] and max(ids[-1] for ids in seen[person].values()) == fid:
                raise ValueError(f"Identity links duplicate {src} at frame {fid}")
            seen[person][src].append(fid)
    votes = defaultdict(dict)
    for x in assignments:
        for fid in range(x["start"], x["end"] + 1):
            person = by_time.get((x["id"], fid))
            if person is None:
                continue
            if votes[person].setdefault(fid, x)["kit"] != x["kit"]:
                raise ValueError(f"Conflicting kit evidence for {x['id']} at frame {fid}")
    out = []
    for person, source in votes.items():
        unanimous = len({r["kit"] for r in source.values()}) == 1
        for src, ids in seen[person].items():
            if unanimous:
                out.append(dict(next(iter(source.values())), id=src, start=ids[0], end=ids[-1]))
                continue
            for k in sorted({r["kit"] for r in source.values()}):
                for lo, hi in _ranges(i for i in ids if i in source and source[i]["kit"] == k):
                    out.append(dict(source[lo], id=src, start=lo, end=hi))
    return sorted(out, key=lambda x: (x["start"], x["id"]))


def _update_head(tracks, patch):
    """A later window may extend or bridge tracks. Only supplied anchors change."""
    start, end, actor = _head_key(patch)
    overlapping = [key for key in tracks if key[2] == actor and key[0] <= end and start <= key[1]]
    if not overlapping:
        return patch
    combined = {}
    anchors = {}
    for key in overlapping:
        # Keep the insertion order on idempotent updates so the runner sees no change.
        old = tracks[key] if key[0] <= start and end <= key[1] else tracks.pop(key)
        combined.update(old)
        anchors.update((row[0], row) for row in old["keyframes"])
    anchors.update((row[0], row) for row in patch["keyframes"])
    return {**combined, **patch, "keyframes": [anchors[f] for f in sorted(anchors)]}


def merge_reviews(reviews: list[dict], replay: dict, *, previous: dict | None = None) -> dict:
    """Merge validated patches in supplied order. Deletions precede additions in each patch."""
    prev = previous or {}
    values = {k: {} for k in (*_KEYS, "kits")}
    xyz_by_frame = {r["frameId"]: r.get("xyz") for r in replay["frames"]}
    original = deepcopy(prev)
    original.setdefault("team", {})
    original["team"]["assignments"] = original.get(
        "assignment_sources", original["team"].get("assignments", [])
    )
    for patch in [original, *reviews]:
        for k, ids in patch.get("remove", {}).items():
            for key in ids:
                if k == "silhouette_bounds":
                    key = (*key[:3], tuple(key[3]) if len(key) == 4 else (0, 0, 0))
                values[k].pop(tuple(key) if isinstance(key, list) else key, None)
        team = patch.get("team", {})
        for key, spec in team.get("kits", {}).items():
            values["kits"].setdefault(key, {}).update(spec)
        for k, seq in {
            **patch.get("evidence", {}),
            "assignments": team.get("assignments", []),
            "links": team.get("links", []),
            **{k: patch.get("pose_review", {}).get(k, []) for k in _POSE},
            "flights": patch.get("flights", []),
        }.items():
            if k not in _KEYS:
                continue
            for row in seq:
                if k == "head_orientations" and patch is not original:
                    row = _update_head(values[k], row)
                key = _KEYS[k](row)
                if k == "flights" and patch is not original:
                    row = _update_flight(values[k].get(key, {}), row, xyz_by_frame)
                if k == "silhouette_bounds":
                    row = {**values[k].get(key, {}), **row}
                if k == "annotations":
                    old = values[k].pop(key, {})
                    joints = {**old.get("joints", {}), **row["joints"]}
                    row = {**old, **row, "joints": {j: p for j, p in joints.items() if p is not None}}
                    if not row["joints"]:
                        continue
                for exclusive in (
                    ("image_centres", "unresolved", "offscreen"),
                    ("inferred_bounces", "rejected_bounces"),
                ):
                    if k in exclusive:
                        for other in exclusive:
                            values[other].pop(key, None)
                values[k][key] = deepcopy(row)

    def rows(k):
        if k == "notes":
            # Preserve narrative order in frozen reviews during a pose-only edit.
            return list(values[k].values())
        return [values[k][key] for key in sorted(values[k])]

    ev = {**prev.get("evidence", {}), **{k: rows(k) for k in sorted(_EVIDENCE)}}
    links = rows("links")
    assignments = rows("assignments")
    pose = {**original.get("pose_review", {}), "annotations": rows("annotations")}
    for name in ("head_orientations", "silhouette_bounds", "gait"):
        if values[name] or name in pose:
            pose[name] = list(values[name].values())
    if pose.get("head_orientations") or pose.get("gait"):
        # Cuts and identity links can arrive after pose evidence in another window.
        ctx = _Window({"frame_ids": xyz_by_frame}, replay)
        ctx.heads(pose.get("head_orientations", []), ev["cuts"], links)
        ctx.gait(pose.get("gait", []), ev["cuts"], links)
    team = {
        "links": links,
        "assignments": _expand_kits(assignments, links, replay["frames"], set(ev["cuts"])),
        "kits": values["kits"],
    }
    flights = rows("flights")
    _check_flights(
        flights,
        ev["cuts"],
        ev["inferred_bounces"] + [p[0] for p in ev["contacts"]] + ev["breaks"],
    )
    result = {
        "evidence": ev,
        "team": team,
        "assignment_sources": assignments,
        "pose_review": pose,
        "flights": flights,
    }
    if prev.get("flight_result") and prev.get("flights", []) == flights:
        result["flight_result"] = prev["flight_result"]
    return result


def load_review(reviewed: Path) -> dict:
    """Resume prior rounds, including frozen measurements of a reviewed flight."""
    path = reviewed / "review_state.json"
    if path.exists():
        state = read(path)
    else:
        spec = reviewed / "flight/visual_inputs.json"
        flights = read(spec) if spec.exists() else []
        state = {
            "evidence": read(reviewed / "evidence.json"),
            "team": read(reviewed / "team/review.json"),
            "pose_review": read(reviewed / "pose_review/review.json"),
            "flights": [flights] if isinstance(flights, dict) else flights,
        }
    if (reviewed / "flight/review.json").is_file():
        state["flight_result"] = read(reviewed / "flight/review.json")
    return state


def _solve_flights(flights, base):
    replay = read(base / "web/data.json")
    frames = {f["frameId"]: f for f in replay["frames"]}
    results = {}
    stats = []
    notes = []

    class FrameNames:
        def format(self, fid):
            return Path(frames[fid]["image"]).name

    for s in flights:
        spec = deepcopy(s)
        seeds = {r[0]: r for r in spec["image_landmarks"]}
        for f in _span(s):
            uv = frames[f].get("visualUv") or frames[f].get("reprojection")
            if uv:
                seeds.setdefault(f, [f, *uv])
        if len(seeds) < 2 or not spec["accepted_from_visual_review"]:
            raise ValueError(f"Flight {_span(s)} requires two search seeds and reviewed visible frames")
        spec["image_landmarks"] = [seeds[f] for f in sorted(seeds)]
        solver = Flight(spec, replay)
        solver.observe(base / "raw_jsons", FrameNames())
        if not solver.valid.any():
            raise ValueError(f"No image support for flight {_span(s)}. Inspect the source crops")
        fit = solver.result()
        p50, p95, mx = fit["statistics"]["reprojection_p50_p95_max_px"]
        vis_n = fit["statistics"]["visibility"].get("visible", 0)
        if vis_n < 3 or p95 > 12.0 or mx > 25.0:
            raise ValueError(
                f"Flight {_span(s)} ballistic fit rejected (visible={vis_n}, p95={p95:.1f}px, max={mx:.1f}px); "
                "split at bounces or omit flights for rolling/bouncing balls"
            )
        stats.append(fit["statistics"])
        notes += fit["notes"]
        for row in fit["frames"]:
            fid = row["frame_id"]
            if row["status"] == "estimated" and str(fid) not in spec["rejected_from_visual_review"]:
                # Retain original measurements and genuine exits outside inspected spans.
                status = frames[fid].get("ballObservation")
                reviewed = any(a <= fid <= b for a, b in spec["accepted_from_visual_review"])
                if status == "visible" or (status == "offscreen" and not reviewed):
                    continue
                if fid in results:
                    continue
            results[fid] = row
    return {
        "frames": [results[f] for f in sorted(results)],
        "statistics": stats[0] if len(stats) == 1 else stats,
        "notes": notes,
    }


def _complete_kits(team, base):
    if not team.get("kits") and not any(x["kit"] in ("gk_home", "gk_away") for x in team["assignments"]):
        return
    initial = read(base / "vlm_plan.json")["kits"]
    for k, s in team["kits"].items():
        ref = initial.get(k, {})
        if "shirt_rgb" not in s and "shirt_rgb" not in ref:
            raise ValueError(f"New kit {k} requires shirt_rgb")
        shirt = s.get("shirt_rgb", ref.get("shirt_rgb"))
        for field in _RGB:
            s.setdefault(field, ref.get(field, shirt))
        s.setdefault("stripe_style", ref.get("stripe_style", "none"))
        s.setdefault("label", ref.get("label", "门将"))
    for x in team["assignments"]:
        if x["kit"] not in initial and x["kit"] not in team["kits"]:
            raise ValueError(f"Missing reviewed kit for {x['kit']}")


def write_review(merged: dict, base: Path, reviewed: Path) -> dict:
    """Materialize solver inputs after all windows and flight measurements are verified."""
    if base.resolve() == reviewed.resolve() or (reviewed / "prediction_lock.sha256").exists():
        raise ValueError("Keep the initial solve and locked predictions in separate folders")
    state = deepcopy(merged)
    result = state.pop("flight_result", None)
    flights = state.get("flights", [])
    if flights and result is None:
        result = _solve_flights(flights, base)
    _complete_kits(state["team"], base)
    for sub in ("team", "pose_review", "flight"):
        (reviewed / sub).mkdir(exist_ok=True, parents=True)
    write(reviewed / "evidence.json", state["evidence"], True)
    for sub in ("team", "pose_review"):
        write(reviewed / sub / "review.json", state[sub], True)
    for rel, content in (("flight/review.json", result), ("flight/visual_inputs.json", flights)):
        path = reviewed / rel
        if content:
            write(path, content, True)
        elif path.exists():
            path.unlink()
    write(reviewed / "review_state.json", state, True)
    if result:
        state["flight_result"] = result
    return state
