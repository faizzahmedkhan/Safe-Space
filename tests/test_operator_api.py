"""The endpoints behind the customer app, run against a throwaway folder."""
import json
import os
import sys
import tempfile
import unittest

from tests import _helpers

try:
    import cv2
    import numpy as np
    import torch
    import inference_core
    import model_registry
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False

CLIP = "incident_gate_2026-12-01_10-00-00.mp4"
GONE = "incident_gate_2026-12-01_09-00-00.mp4"


@unittest.skipUnless(HAVE, "torch/cv2 not installed")
class OperatorApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        cls.dir = tempfile.TemporaryDirectory()
        os.chdir(cls.dir.name)
        cls.env = {k: os.environ.pop(k, None) for k in ("SAFESPACE_API_KEY", "SAFESPACE_MODEL", "SAFESPACE_LOG_DIR")}
        open("w.pth", "w").close()
        os.makedirs("evidence")
        os.makedirs("data/safe")
        vw = cv2.VideoWriter(f"evidence/{CLIP}", cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 360))
        for i in range(20):
            vw.write(np.full((360, 640, 3), i * 10, np.uint8))
        vw.release()
        open(f"data/safe/{GONE}", "w").close()  # labelled before verdicts were stored
        with open("alerts.json", "w") as f:
            json.dump([
                {"camera_id": "gate", "timestamp": "2026-12-01_09-00-00", "confidence": 90, "evidence_file": f"evidence/{GONE}"},
                {"camera_id": "gate", "timestamp": "2026-12-01_10-00-00", "confidence": 90, "evidence_file": f"evidence/{CLIP}"},
            ], f)

        def loader(path, device=None):
            return torch.nn.Identity(), {
                "version": "stub", "name": "stub", "path": path, "thresholds_from_sidecar": False,
                "thresholds": inference_core.default_thresholds(),
            }

        cls.real = model_registry.ModelRegistry
        model_registry.ModelRegistry = lambda device=None: cls.real(
            device=device, loader=loader,
            choices=[("crowd", "Crowd", "w.pth"), ("crowd_relaxed", "Relaxed", "w.pth", {"suitable_fraction": 0.25})],
        )
        sys.modules.pop("main", None)
        import main
        cls.main = main

    @classmethod
    def tearDownClass(cls):
        model_registry.ModelRegistry = cls.real
        sys.modules.pop("main", None)
        os.chdir(cls.old_cwd)
        for k, v in cls.env.items():
            if v is not None:
                os.environ[k] = v
        cls.dir.cleanup()

    def _alert(self, clip):
        return next(a for a in self.main.get_alerts(limit=50)["recent"] if a["clip"] == clip)

    def test_new_model_with_relaxed_framing_is_the_default(self):
        self.assertEqual(self.main.MODELS.active_id, "crowd_relaxed")
        self.assertEqual(self.main.MODELS.active.thresholds["suitable_fraction"], 0.25)

    def test_old_labels_and_missing_clips_are_reported(self):
        a = self._alert(GONE)
        self.assertEqual(a["review"]["verdict"], "false_alarm")
        self.assertFalse(a["clip_available"])
        self.assertTrue(self._alert(CLIP)["clip_available"])

    def test_review_is_stored_and_changing_it_moves_the_training_copy(self):
        m = self.main
        review = lambda v: m.review_alert(CLIP, m.ReviewRequest(verdict=v))  # noqa: E731
        safe, unsafe = f"data/safe/{CLIP}", f"data/unsafe/{CLIP}"
        review("confirmed")
        self.assertEqual((os.path.isfile(safe), os.path.isfile(unsafe)), (False, True))
        review("false_alarm")
        self.assertEqual((os.path.isfile(safe), os.path.isfile(unsafe)), (True, False))
        self.assertEqual(self._alert(CLIP)["review"]["verdict"], "false_alarm")
        with open("alerts.json") as f:
            self.assertEqual(json.load(f)[1]["review"]["verdict"], "false_alarm")
        review(None)
        self.assertFalse(os.path.isfile(safe))
        self.assertIsNone(self._alert(CLIP)["review"])
        self.assertEqual(m.activity.recent(1)[0]["verdict"], "cleared")

    def test_review_rejects_bad_input(self):
        m = self.main
        for clip, verdict, code in ((CLIP, "maybe", 400), ("nope.mp4", "confirmed", 404), ("", "confirmed", 404)):
            with self.assertRaises(m.HTTPException) as ctx:
                m.review_alert(clip, m.ReviewRequest(verdict=verdict))
            self.assertEqual(ctx.exception.status_code, code)

    def test_poster_is_made_once_and_scaled(self):
        r = self.main.get_evidence_poster(CLIP)
        self.assertEqual(cv2.imread(r.path).shape[:2], (270, 480))
        with self.assertRaises(self.main.HTTPException):
            self.main.get_evidence_poster(GONE)

    def test_rename_and_frame_of_an_idle_camera(self):
        m = self.main
        m.create_camera(m.CameraCreateRequest(camera_id="hall", label="Hall"))
        m.rename_camera("hall", m.CameraRenameRequest(label=" Main hall "))
        self.assertEqual(m.camera_status("hall")["label"], "Main hall")
        self.assertEqual(m.camera_frame("hall").status_code, 204)
        with self.assertRaises(m.HTTPException):
            m.reconnect_camera("hall")  # never connected
        self.assertEqual(m.activity.recent(1)[0]["event"], "camera_renamed")
        m.delete_camera("hall")  # never connected, so its removal is not logged
        self.assertEqual(m.activity.recent(1)[0]["event"], "camera_renamed")

    def test_storage(self):
        s = self.main.get_storage()
        self.assertEqual((s["clips"], s["max_days"]), (1, 30))


if __name__ == "__main__":
    unittest.main()
