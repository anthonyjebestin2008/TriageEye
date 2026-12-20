import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np

from triageeye import hospitals, synthetic, triage, viz
from triageeye.config import Config
from triageeye.models import Detection
from triageeye.pipeline import IterSource, Pipeline
from triageeye.server import serve
from triageeye.tracker import CentroidTracker


def run(name, seed=0):
    p = Pipeline(Config(), IterSource(synthetic.frames(name, seed), 25),
                 run_dir=tempfile.mkdtemp(), log=lambda *a: None)
    return p, p.run()


class TestScenarios(unittest.TestCase):
    def test_every_scenario_matches_ground_truth(self):
        for name in synthetic.SCENARIOS:
            for seed in (0,):
                _, incs = run(name, seed)
                truth = synthetic.TRUTH[name]
                self.assertEqual(len(incs) == 1, truth["incident"], f"{name} s{seed}: {len(incs)} incidents")
                if truth["incident"]:
                    f = incs[0]["flags"]
                    for k in ("crash", "persons_down", "fire", "two_wheeler", "pedestrian"):
                        self.assertEqual(f[k], truth[k], f"{name} s{seed}: flag {k}")
                    self.assertEqual(f["hit_and_run_suspected"], truth["hit_and_run"], f"{name} s{seed}: hit&run")

    def test_crash_alert_is_fast(self):
        _, incs = run("crash_bike")
        self.assertLess(incs[0]["timeline"]["detection_delay_s"], 1.0)

    def test_evidence_files_written(self):
        p, incs = run("crash_bike")
        d = incs[0]["evidence"]["dir"]
        for fn in ("snapshot_public.jpg", "snapshot_clean.jpg", "clip_public.mp4", "clip_clean.mp4"):
            self.assertTrue(os.path.getsize(os.path.join(d, fn)) > 1000, fn)


class TestUnits(unittest.TestCase):
    def test_tracker_keeps_ids(self):
        tr = CentroidTracker()
        ids = []
        for i in range(10):
            out = tr.update([Detection("car", (10 + 5 * i, 10, 50 + 5 * i, 40))], i / 25, 640)
            ids.append(out[0].id)
        self.assertEqual(len(set(ids)), 1)

    def test_severity_levels(self):
        base = {"crash": False, "fire": False, "persons_down": 0, "two_wheeler": False,
                "pedestrian": False}
        self.assertEqual(triage.score({**base, "crash": True})[1], "MEDIUM")
        self.assertEqual(triage.score({**base, "crash": True, "two_wheeler": True})[1], "HIGH")
        self.assertEqual(triage.score({**base, "crash": True, "persons_down": 1})[1], "CRITICAL")

    def test_nearest_hospital(self):
        h = hospitals.nearest(13.0224, 80.1862)       # at MIOT's coordinates
        self.assertIn("MIOT", h["name"])
        self.assertLess(h["distance_km"], 0.5)

    def test_privacy_blur_destroys_detail(self):
        rs = np.random.RandomState(0)
        img = rs.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        out = viz.privacy_blur(img, [("person", (20, 20, 60, 80))])
        self.assertFalse(np.array_equal(out[20:80, 20:60], img[20:80, 20:60]))
        self.assertTrue(np.array_equal(out[:10], img[:10]))   # outside boxes untouched


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe, cls.incs = run("crash_bike")
        cls.srv = serve(cls.pipe.state, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def _get(self, path, headers=None, method="GET"):
        req = urllib.request.Request(self.base + path, headers=headers or {}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_dashboard_and_api(self):
        self.assertEqual(self._get("/")[0], 200)
        code, body = self._get("/api/incidents")
        data = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(len(data), 1)
        self.assertNotIn("dir", data[0]["evidence"])          # server paths are not leaked

    def test_clean_evidence_needs_pin(self):
        inc_id = self.incs[0]["id"]
        self.assertEqual(self._get(f"/evidence/{inc_id}/snapshot_public.jpg")[0], 200)
        self.assertEqual(self._get(f"/evidence/{inc_id}/snapshot_clean.jpg")[0], 403)
        self.assertEqual(self._get(f"/evidence/{inc_id}/snapshot_clean.jpg?pin=wrong")[0], 403)
        self.assertEqual(self._get(f"/evidence/{inc_id}/snapshot_clean.jpg?pin={Config().pin}")[0], 200)

    def test_path_traversal_blocked(self):
        inc_id = self.incs[0]["id"]
        self.assertEqual(self._get(f"/evidence/{inc_id}/..%2F..%2Fincidents.json")[0], 404)
        self.assertEqual(self._get("/evidence/..%2F..%2Fetc/passwd")[0], 404)

    def test_dispatch_requires_pin_and_records_time(self):
        inc_id = self.incs[0]["id"]
        self.assertEqual(self._get(f"/api/incidents/{inc_id}/dispatch", method="POST")[0], 403)
        code, body = self._get(f"/api/incidents/{inc_id}/dispatch", {"X-Pin": Config().pin}, "POST")
        self.assertEqual(code, 200)
        tl = json.loads(body)["timeline"]
        self.assertIsNotNone(tl["dispatch_wall"])
        self.assertIn("impact_to_dispatch_s", tl)


if __name__ == "__main__":
    unittest.main()
