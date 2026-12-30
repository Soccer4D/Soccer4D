"""Synthetic smoke tests for the offline image-review contract."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from soccer_recon.reconstruction import review_images as review


class ReviewImagesTest(TestCase):
    def test_playwright_driver_discovery_and_explicit_overrides(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            driver = root / "driver"
            (driver / "package").mkdir(parents=True)
            node = driver / ("node.exe" if os.name == "nt" else "node")
            node.touch()
            spec = SimpleNamespace(origin=str(root / "__init__.py"))
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(review.importlib.util, "find_spec", return_value=spec),
            ):
                binary, env = review._playwright()
                self.assertEqual(binary, str(node))
                self.assertEqual(env["SOCCER_PLAYWRIGHT_PACKAGE"], str(driver / "package"))
                os.environ.update(SOCCER_PLAYWRIGHT_NODE="custom-node", SOCCER_PLAYWRIGHT_PACKAGE="custom-pw")
                binary, env = review._playwright()
                self.assertEqual(binary, "custom-node")
                self.assertEqual(env["SOCCER_PLAYWRIGHT_PACKAGE"], "custom-pw")

    def test_gait_rechecks_edits_and_auto_peaks_without_interpolation(self):
        ids = list(range(20, 40))
        frames = {t: {"cutBefore": t == 30} for t in ids}
        motion = {
            t: [{"id": name, "joints": {"pelvis": [0, 0, 1]}} for name in ("a", "b", "c", "d")] for t in ids
        }
        motion[22][0]["interpolated"] = True
        report = {
            "reviewed_intervals": [{"id": "d", "start": 23, "end": 26}],
            "alerts": [
                {"id": name, "frame_id": 28, "start": 27, "end": 29, "severity": score}
                for name, score in zip("abc", [5, 4, 3], strict=True)
            ],
        }
        jobs = review._gait_jobs([ids], frames, motion, {}, report, 30, set())
        keys = {(r["frame_id"], r["id"]) for r in jobs}
        self.assertNotIn((22, "a"), keys)
        self.assertNotIn((21, "a"), keys)
        self.assertNotIn((30, "b"), keys)
        self.assertIn((28, "c"), keys)
        self.assertTrue(all((t, "d") in keys for t in range(23, 27)))

    def test_gait_bursts_and_crops_reset_on_reused_source_id(self):
        ids = list(range(21, 31))
        frames = {t: {"frameId": t, "imageSize": [160, 96], "camera": {}} for t in ids}
        motion = {
            t: [{"id": "first" if t < 26 else "second", "sourceId": "a", "joints": {"pelvis": [0, 0, 1]}}]
            for t in ids
        }
        report = {"runs": [{"id": "a", "start": 21, "end": 25}]}
        jobs = review._gait_jobs([ids], frames, motion, {}, report, 30, set())
        self.assertEqual([job["frame_id"] for job in jobs], ids[:5])
        report["runs"].append({"id": "a", "start": 26, "end": 30})
        jobs = review._gait_jobs([ids], frames, motion, {}, report, 30, set())
        self.assertEqual([job["frame_id"] for job in jobs], ids)
        source = np.zeros((96, 160, 3), np.uint8)
        sizes = {}
        for t, height in [(25, 75), (26, 20)]:
            p = dict(motion[t][0], box=[40, 12, 55, 12 + height], joints={})
            _, row = review._sequence_tile(source, source, frames[t], p, "home", {}, sizes)
        self.assertEqual(row["crop"][2], 27)

    def _dense_fixture(self, base, ids, empty=()):
        web = base / "web"
        web.mkdir(parents=True)
        (base / "raw_jsons").mkdir()
        camera = {
            "C": [0, 0, 0],
            "K": [[100, 0, 80], [0, 100, 48], [0, 0, 1]],
            "R": np.eye(3).tolist(),
        }
        frames = []
        for i in ids:
            name = f"{i:011d}.jpg"
            path = base / "raw_jsons" / name
            self.assertTrue(cv2.imwrite(str(path), np.full((96, 160, 3), 31, np.uint8)))
            players = (
                []
                if i in empty
                else [
                    {
                        "id": "p7",
                        "sourceId": "p1",
                        "team": "home",
                        "box": [30, 24, 51, 67],
                        "joints": {
                            "head": [-2, -1, 5],
                            "leftWrist": [-2, -2.3, 5],
                            "rightToe": [0.2, 2.3, 5],
                        },
                    },
                    {"id": "p2", "team": "away", "box": [99, 11, 142, 78]},
                    {"id": "p3", "team": "gk", "box": [54, 33, 78, 66]},
                    {"id": "p4", "sourceId": None, "team": "home", "box": [0, 0, 160, 96]},
                ]
            )
            frames.append(
                {
                    "frameId": i,
                    "image": name,
                    "imageSize": [160, 96],
                    "camera": camera,
                    "ballObservation": "offscreen",
                    "players": players,
                }
            )
        (web / "data.json").write_text(json.dumps({"meta": {"fps": 25}, "frames": frames}))
        (web / "motion.json").write_text(json.dumps({"frames": frames}))
        (web / "players_appearance.json").write_text('{"actors":[]}')
        (base / "vlm_plan.json").write_text(
            json.dumps(
                {
                    "player_pose_overrides": {
                        "p1": {"action": "kick_left", "event_frame": 104},
                        "p3": [{"action": "gk_dive", "start": 105, "end": 108}],
                    }
                }
            )
        )

    @staticmethod
    def _dense_capture(replay, cache, ids):
        for i in ids:
            cv2.imwrite(str(cache / f"{i}.jpg"), np.full((96, 160, 3), 221, np.uint8))

    def test_dense_coverage_pagination_and_original_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = list(range(101, 139))
            self._dense_fixture(root, ids)
            angles = {"yaw": -20, "elevation": -11, "roll": 1, "screen_right_yaw": -22, "relative_yaw": 2}
            with (
                patch.object(review, "capture_frames", side_effect=self._dense_capture) as capture,
                patch(
                    "soccer_recon.reconstruction.review_diagnostics.head_directions",
                    return_value={(104, "p1"): angles},
                ),
            ):
                (pack,) = review.make_review_pack(
                    root,
                    root,
                    root / "out",
                    dense=True,
                    focus={112: ["p2", "p1", "p2", "p4", "p9"]},
                )
            self.assertEqual(capture.call_count, 1)
            self.assertEqual(capture.call_args.args[-1], ids)
            brief = pack["brief"]
            self.assertLess(len(brief["sampled_frames"]), len(ids))
            rows = brief["pose_sequence"]
            keys = [(r["frame_id"], r["id"]) for r in rows]
            self.assertEqual(len(set(keys)), len(keys))
            self.assertEqual(sorted({fid for fid, _ in keys}), ids)
            self.assertIn((104, "p1"), keys)
            self.assertIn((105, "p3"), keys)
            self.assertIn((105, "p1"), keys)
            self.assertIn((101, "p2"), keys)
            self.assertEqual([sid for fid, sid in keys if fid == 112], ["p1", "p2"])
            self.assertEqual(brief["unshown_targets"], [[112, "p4"], [112, "p9"]])
            row = rows[keys.index((104, "p1"))]
            self.assertEqual(row["actor_id"], "p7")
            self.assertEqual({k: row[k] for k in angles}, angles)
            x, y, w, h = row["crop"]
            # Both wrist and toe are outside the detector box but inside the source.
            for u, v in ((40, 2), (84, 94)):
                self.assertTrue(x <= u < x + w and y <= v < y + h)
            x, y, w, h = row["head_crop"]
            self.assertTrue(x <= 40 < x + w and y <= 28 < y + h)
            self.assertEqual(
                [p.name for p in pack["images"]],
                [
                    "comparison.jpg",
                    "pose.jpg",
                    "ball.jpg",
                    "actors.jpg",
                    "pose_sequence_01.jpg",
                    "pose_sequence_02.jpg",
                ],
            )
            for path in pack["images"][4:]:
                self.assertLessEqual(sum(r["page"] == path.name for r in rows), 30)
                page = cv2.imread(str(path))
                self.assertLessEqual(max(page.shape), 2048)
                self.assertLess(page[100, 68, 0], 50)
                self.assertGreater(page[100, 400, 0], 200)
                self.assertLess(page[100, 562, 0], 50)
                self.assertGreater(page[163, 562, 0], 200)
            self.assertEqual(json.loads((pack["images"][0].parent / "brief.json").read_text()), brief)

    def test_complete_window_can_be_reviewed_while_later_views_render(self):
        from soccer_recon.reconstruction import review_multiview

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = list(range(101, 165))
            self._dense_fixture(root, ids)
            path = root / "web/motion.json"
            motion = json.loads(path.read_text())
            for frame in motion["frames"]:
                frame["players"][0]["joints"]["pelvis"] = [-2, 0, 5]
            path.write_text(json.dumps(motion))
            first = Event()
            published = []

            def render(replay, output, jobs, *, _stream):
                self.assertTrue(_stream)
                output.mkdir()
                results = []
                for job in jobs:
                    if job["frame_id"] == 133:
                        self.assertTrue(first.wait(10), "first ready window was blocked on later frames")
                    views = review_multiview._view_paths(output, job["frame_id"], job["id"])
                    for view in views.values():
                        temp = view.with_name("writing.jpg")
                        self.assertTrue(cv2.imwrite(str(temp), np.full((164, 164, 3), 124, np.uint8)))
                        temp.replace(view)
                    results.append(dict(**job, **views))
                return results

            def ready(pack):
                self.assertTrue(all(p.is_file() for p in pack["images"]))
                brief = json.loads((pack["images"][0].parent / "brief.json").read_text())
                self.assertEqual(pack["brief"], brief)
                self.assertEqual([r["frame_id"] for r in brief["gait_views"]], pack["frame_ids"])
                published.append(pack["window_id"])
                first.set()

            with (
                patch.object(review, "capture_frames", side_effect=self._dense_capture),
                patch.object(review_multiview, "render_multiview", side_effect=render),
            ):
                gait = {}
                packs = review.make_review_pack(
                    root, root, root / "out", frames_per_window=32, actor_ids=["p1"],
                    dense=True, gait=gait, on_window=ready,
                )
            self.assertEqual(published, [1, 2])
            self.assertEqual([p["window_id"] for p in packs], [1, 2])
            self.assertEqual(gait["coverage"]["five_view_samples"], 64)

    def test_dense_detail_only_uses_requested_frames_and_no_players_still_has_four_images(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._dense_fixture(root, range(101, 116), empty=[103, 104])
            with patch.object(review, "capture_frames", side_effect=self._dense_capture) as capture:
                (pack,) = review.make_review_pack(
                    root,
                    root,
                    root / "detail",
                    frame_ids=[114, 111, 114],
                    actor_ids=["p1"],
                    dense=True,
                    focus={111: ["p2"]},
                )
                self.assertEqual(capture.call_args.args[-1], [111, 114])
                self.assertEqual(
                    [(r["frame_id"], r["id"]) for r in pack["brief"]["pose_sequence"]],
                    [(111, "p1"), (111, "p2"), (114, "p1")],
                )
                (empty,) = review.make_review_pack(
                    root, root, root / "none", dense=True, frame_ids=[103, 104]
                )
                self.assertEqual(len(empty["images"]), 4)
                self.assertEqual(empty["brief"]["pose_sequence"], [])

    def test_dense_keeps_adjacent_targets_and_resets_at_cut(self):
        frames, motion = {}, {}
        for f in (5, 6, 7, 8):
            motion[f] = [
                {"id": "p1", "box": [1, 10, 20, 77 if f == 5 else 74]},
                {"id": "p2", "box": [70, 10, 96, 75]},
            ]
            frames[f] = {"frameId": f, "imageSize": [120, 90], "players": motion[f], "cutBefore": f == 7}
        rows = review._dense_subjects(list(frames), frames, motion, {}, {}, None, 25)
        self.assertEqual([r[0]["id"] for r in rows.values()], ["p1", "p1", "p2", "p2"])
        plan = {"kick_frames": [{"frame_id": 7, "actor_id": "p1"}]}
        events = review._pose_events(frames, plan, 25)
        self.assertEqual(events, {7: {"p1"}, 8: {"p1"}})

    def test_selection_and_detail_ids(self):
        frames = {i: {"players": []} for i in range(24, 84)}
        frames[31]["players"] = [{"id": "p1", "box": [2, 4, 6, 8]}]
        chosen = review._sample(list(frames), frames, [48], 50)
        self.assertTrue({24, 31, 45, 48, 51, 83}.issubset(chosen))
        self.assertEqual(review._windows(frames, 4, [80, 30, 30]), [[30, 80]])
        self.assertEqual([i for w in review._windows(frames, 17, None) for i in w], list(frames))
        for bad in ([20], [], [80, 93]):
            with self.assertRaises(ValueError):
                review._windows(frames, 4, bad)

    def test_source_coordinates_and_lens(self):
        rect = review._rect((640, 360), [636, 314], 120)
        self.assertEqual(rect, [520, 240, 120, 120])
        self.assertEqual(review._tile_xy([540, 260], rect, (180, 180)), (30, 30))
        camera = {
            "C": [1, 2, 3],
            "K": [[100, 0, 55], [0, 120, 70], [0, 0, 1]],
            "R": np.eye(3).tolist(),
            "k1": 0.2,
        }
        projected = review._joints({"joints": {"head": [2, 2, 5], "pelvis": [0, 0, -1]}}, camera)
        self.assertEqual(projected, {"head": [107.5, 70.0]})

    def test_old_stadium_textures_do_not_enter_turf_review(self):
        with TemporaryDirectory() as tmp:
            web = Path(tmp)
            for side in ("near", "far"):
                path = web / f"ad_boards_{side}.jpg"
                self.assertTrue(cv2.imwrite(str(path), np.full((64, 1024, 3), 230, np.uint8)))
            self.assertFalse(review._turf_edges(web))
            (web / "pitch_rgb.jpg").write_bytes(b"invalid")
            self.assertFalse(review._turf_edges(web))

    def test_pack_uses_original_id_and_separates_observations(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            replay = root / "revised"
            for d in (base / "raw_jsons", base / "web", replay / "web"):
                d.mkdir(parents=True)

            def image(path, color):
                self.assertTrue(cv2.imwrite(str(path), np.full((96, 160, 3), color, np.uint8)))

            def capture(replay, cache, ids):
                for i in ids:
                    image(cache / f"{i}.jpg", 201)

            frames, motion = [], []
            for i in range(77, 80):
                name = f"{i:011d}.jpg"
                image(base / "raw_jsons" / name, 41)
                camera = {
                    "C": [0, 0, 0],
                    "K": [[100, 0, 80], [0, 100, 48], [0, 0, 1]],
                    "R": np.eye(3).tolist(),
                }
                p = {
                    "id": "p8",
                    "sourceId": "p2",
                    "team": "home",
                    "box": [72, 20, 94, 81],
                    "joints": {"pelvis": [0, 0, 5]},
                }
                frames.append(
                    {
                        "frameId": i,
                        "image": "frames/" + name,
                        "imageSize": [160, 96],
                        "camera": camera,
                        "xyz": [0, 0, 4],
                        "players": [p],
                        "ballObservation": "estimated",
                        "reprojection": [80, 48],
                    }
                )
                motion.append({"frameId": i, "players": [p]})
            replay_data = json.dumps({"meta": {"fps": 25}, "frames": frames})
            for folder in (base, replay):
                (folder / "web/data.json").write_text(replay_data)
            (base / "vlm_plan.json").write_text('{"kick_frames":[{"frame_id":77}]}')
            (replay / "web/motion.json").write_text(json.dumps({"frames": motion}))
            (replay / "web/players_appearance.json").write_text('{"actors":[{"id":"p8","kit":"home"}]}')
            # Take edge crops from the revised grass, preserving the field's +Y and -Y order.
            image(base / "web/pitch_rgb.jpg", 235)
            turf = np.zeros((240, 354, 3), np.uint8)
            turf[:24] = (60, 120, 30)
            turf[-24:] = (30, 210, 95)
            self.assertTrue(cv2.imwrite(str(replay / "web/pitch_rgb.jpg"), turf))
            with patch.object(review, "capture_frames", capture):
                packs = review.make_review_pack(base, replay, root / "out", frames_per_window=2)
            self.assertEqual([p["frame_ids"] for p in packs], [[77, 78], [79]])
            self.assertEqual([p["window_id"] for p in packs], [1, 2])
            for pack in packs:
                b = pack["brief"]
                self.assertEqual(len(pack["images"]), 4)
                self.assertEqual(b["actors"][0][:2], ["p2", "home"])
                self.assertEqual(b["poses"][0]["id"], "p2")
                self.assertEqual(b["poses"][0]["depth_to_ball_m"], 1.0)
                self.assertEqual(b["all_contacts"], [{"frame_id": 77, "xyz": [0, 0, 4]}])
                self.assertEqual(b["balls"][0][-1], "estimated")
                self.assertEqual(json.loads((pack["images"][0].parent / "brief.json").read_text()), b)
                self.assertTrue(all(p.is_file() for p in pack["images"]))
                comparison = cv2.imread(str(pack["images"][0]))
                self.assertLess(comparison[80, 100, 0], 65)
                self.assertGreater(comparison[80, 710, 0], 180)
                colors = comparison[:, 100].astype(int)
                far = np.where(np.max(np.abs(colors - [60, 120, 30]), axis=1) < 5)[0]
                near = np.where(np.max(np.abs(colors - [30, 210, 95]), axis=1) < 5)[0]
                self.assertTrue(len(far) > 20 and len(near) > 20 and far.max() < near.min())
                self.assertIn("evidence.notes", b["guide"]["comparison.jpg"])

    def test_gait_alerts_are_clipped_to_shown_contiguous_frames(self):
        alert = {
            "id": "p8",
            "frame_id": 446,
            "kind": "foot_slide",
            "start": 444,
            "end": 450,
            "severity": 3.5,
            "reason": "check slide",
        }
        report = {"alerts": [dict(alert)]}
        frames = {
            446: {"frameId": 446, "players": [{"id": "p8"}]},
            447: {"frameId": 447, "players": [{"id": "p8"}]},
            448: {"frameId": 448, "players": [{"id": "p8"}]},
        }
        pack = {
            "frame_ids": [445, 446, 447, 448, 449],
            "images": [Path("/tmp/comparison.jpg")],
            "brief": {
                "pose_sequence": [{"frame_id": 446, "id": "p8"}],
                "sampled_frames": [447],
                "guide": {},
            },
        }
        review._gait_pages(pack, {}, Path("/tmp"), Path("/tmp"), frames, {}, report)
        # Frame 446 is in pose_sequence and 447 in sampled_frames; 445 and 448 are unshown.
        self.assertEqual(pack["brief"]["gait_alerts"][0]["start"], 446)
        self.assertEqual(pack["brief"]["gait_alerts"][0]["end"], 447)
        # Full-clip report alerts remain untouched for gait_audit.json.
        self.assertEqual((report["alerts"][0]["start"], report["alerts"][0]["end"]), (444, 450))
