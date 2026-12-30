"""Read-only camera planning and batch capture contract for the pose sheets."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from soccer_recon.reconstruction import review_multiview as review


class ReviewMultiviewTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.web = self.root / "web"
        self.web.mkdir()

    def _fixture(self):
        frames, motion = [], []
        for t, x in [
            (201, 0.0),
            (202, 0.3),
            (203, 0.6),
            (204, 0.0),
            (205, -0.3),
            (206, 0.0),
            (207, 0.0),
            (210, 4.0),
            (211, 6.0),
            (212, 8.0),
        ]:
            frames.append({"frameId": t, "shotId": int(t >= 206), "cutBefore": t == 204})
            # p9 is a linked playback actor. Explicit nulls are not source observations.
            p = {"id": "p9", "sourceId": "p2" if t != 211 else None, "xy": [x, 0], "heading": math.pi / 2}
            motion.append({"frameId": t, "players": [p, {"id": "p1", "xy": [1, -2], "heading": math.pi}]})
        (self.web / "data.json").write_text(json.dumps({"meta": {"fps": 30}, "frames": frames}))
        (self.web / "motion.json").write_text(json.dumps({"frames": motion}))

    def test_velocity_cut_shot_gap_and_identity(self):
        self._fixture()
        keys = {(i, "p2") for i in (202, 203, 204, 205, 206, 207, 210, 212)}
        jobs = review._plan(self.web, keys)
        self.assertEqual([j["frame_id"] for j in jobs], sorted(fid for fid, _ in keys))
        self.assertTrue(all(j["actor"] == "p9" for j in jobs))
        np.testing.assert_allclose(
            [math.cos(j["heading"]) for j in jobs], [1, 1, -1, -1, 0, 0, 0, 0], atol=1e-8
        )
        # Sampling a subset must preserve camera orientation and framing.
        self.assertEqual(review._plan(self.web, {(202, "p2")}), jobs[:1])
        for key in ((211, "p2"), (211, "p9"), (201, "p9"), (0, "p2")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "No motion"):
                review._plan(self.web, {key})

    def test_circular_smoothing_and_speed_limit(self):
        headings = np.radians([179, -179] * 6 + [0] * 25)
        a = review._follow_angles(np.zeros((len(headings), 2)), headings, 30)
        self.assertTrue(np.all(np.cos(a[:7]) < -0.99))
        self.assertGreater(math.cos(a[-1]), 0.99)
        self.assertLessEqual(np.max(abs(np.diff(a))), math.radians(7) + 1e-8)

    def test_cameras_reset_when_one_source_id_changes_actor_or_loses_observation(self):
        self._fixture()
        path = self.web / "motion.json"
        motion = json.loads(path.read_text())
        frames = motion["frames"]
        frames[2]["players"][0]["id"] = "p8"
        path.write_text(json.dumps(motion))
        jobs = review._plan(self.web, {(i, "p2") for i in (201, 202, 203)})
        self.assertEqual([job["actor"] for job in jobs], ["p9", "p9", "p8"])
        np.testing.assert_allclose([job["heading"] for job in jobs], [0, 0, math.pi / 2])

        for invalid in ({"interpolated": True}, {"poseSource": "interpolated"}, {"visible": False}):
            with self.subTest(invalid=invalid):
                frames[1]["players"][0] = dict(frames[0]["players"][0], xy=[0.3, 0], **invalid)
                path.write_text(json.dumps(motion))
                self.assertAlmostEqual(review._plan(self.web, {(201, "p2")})[0]["heading"], math.pi / 2)
                with self.assertRaisesRegex(ValueError, "No motion"):
                    review._plan(self.web, {(202, "p2")})

    def test_facing_fallback_and_adaptive_crop(self):
        p = {
            "joints": {
                "pelvis": [3.0, 5.0, 0.5],
                "leftShoulder": [2.8, 5.0, 0.7],
                "rightShoulder": [3.2, 5.0, 0.7],
                "rightWrist": [3.0, 6.6, 0.4],
            }
        }
        normal = {**p, "joints": {k: v for k, v in p["joints"].items() if k != "rightWrist"}}
        stationary = review._cameras([normal], 30)[0]
        self.assertAlmostEqual(stationary["heading"], math.pi / 2)
        self.assertEqual(stationary["target"][:2], [3, 5])
        self.assertLess(stationary["target"][2], 0.6)
        a, b, c = review._cameras([normal, p, normal], 30)
        self.assertGreater(b["distance"], stationary["distance"])
        self.assertLessEqual(b["distance"] - a["distance"], 0.051)
        self.assertEqual(a, c)

    def test_empty_and_invalid_requests_do_not_start_browser(self):
        with patch.object(review, "_playwright") as browser:
            self.assertEqual(review.render_multiview(self.web, self.root, []), [])
            for fid, sid in [(True, "p1"), (2.5, "p2"), (1, None), (1, "")]:
                with self.subTest(fid=fid, sid=sid), self.assertRaises(ValueError):
                    review.render_multiview(self.web, self.root, [{"frame_id": fid, "id": sid}])
            browser.assert_not_called()

    def test_batch_order_duplicates_and_actor_selection(self):
        self._fixture()
        out = self.root / "images"
        jobs = [
            {"frame_id": fid, "id": sid} for fid, sid in [(205, "p2"), (201, "p1"), (201, "p2"), (205, "p2")]
        ]

        def capture(command, **kwargs):
            self.assertEqual(Path(command[1]).name, "review_multiview.cjs")
            request = json.loads(kwargs["input"])
            self.assertEqual(Path(request["web"]), self.web.resolve())
            self.assertEqual(len(request["jobs"]), 3)
            for i, job in enumerate(request["jobs"]):
                for view, shade in (("side", 1), ("rear", 2)):
                    value = job["frame_id"] - 200 + shade * 10 + int(job["actor"][1])
                    data = np.full((request["size"], request["size"], 3), value, np.uint8)
                    path = Path(request["output"]) / f"{i}_{view}.jpg"
                    self.assertTrue(cv2.imwrite(str(path), data))
            return SimpleNamespace(returncode=0)

        with (
            patch.object(review, "_playwright", return_value=("node", {})),
            patch.object(review.subprocess, "run", side_effect=capture) as process,
        ):
            rows = review.render_multiview(self.root, out, jobs)
            process.assert_called_once()
        self.assertEqual(rows[0], rows[-1])
        self.assertEqual(len(list(out.glob("*.jpg"))), 6)
        for row, job in zip(rows, jobs):
            self.assertEqual({k: row[k] for k in job}, job)
            for key, bias in (("side", 10), ("rear", 20)):
                path = row[key]
                self.assertEqual(path.parent, out)
                image = cv2.imread(str(path))
                self.assertEqual(image.shape, (164, 164, 3))
                expected = job["frame_id"] - 200 + bias + (9 if job["id"] == "p2" else 1)
                self.assertEqual(image[0, 0, 0], expected)

    def test_failed_browser_does_not_reuse_a_previous_result(self):
        self._fixture()
        stale = self.root / "201_p2_side.jpg"
        stale.write_bytes(b"previous")
        with (
            patch.object(review, "_playwright", return_value=("node", {})),
            patch.object(
                review.subprocess, "run", return_value=SimpleNamespace(returncode=1, stderr="no WebGL")
            ),
            self.assertRaisesRegex(RuntimeError, "no WebGL"),
        ):
            review.render_multiview(self.web, self.root, [{"frame_id": 201, "id": "p2"}])
        self.assertEqual(stale.read_bytes(), b"previous")

    def test_streaming_only_uses_a_fresh_directory_and_orders_shards_by_frame(self):
        self._fixture()
        jobs = [
            {"frame_id": t, "id": actor}
            for t in (203, 202, 201)
            for actor in ("p2", "p1")
        ]
        out = self.root / "private"

        def capture(command, **kwargs):
            request = json.loads(kwargs["input"])
            self.assertEqual([j["frame_id"] for j in request["jobs"]], [201, 202, 203])
            for job, names in zip(request["jobs"], request["names"], strict=True):
                for angle in ("side", "rear"):
                    path = Path(request["output"]) / names[angle]
                    self.assertEqual(path, out / f"{job['frame_id']}_{job['id']}_{angle}.jpg")
                    self.assertTrue(cv2.imwrite(str(path), np.full((164, 164, 3), 125, np.uint8)))
            return SimpleNamespace(returncode=0)

        with (
            patch.object(review, "_playwright", return_value=("node", {})),
            patch.object(review, "_webgl_workers", return_value=2),
            patch.object(review.subprocess, "run", side_effect=capture) as process,
        ):
            rows = review.render_multiview(self.web, out, jobs, _stream=True)
            self.assertEqual([{k: row[k] for k in ("frame_id", "id")} for row in rows], jobs)
            with self.assertRaises(FileExistsError):
                review.render_multiview(self.web, out, jobs, _stream=True)
            self.assertEqual(process.call_count, 2)
