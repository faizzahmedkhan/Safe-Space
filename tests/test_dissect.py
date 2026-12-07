"""Crop explainer records, Grad-CAM / what-if tests, and held-out evaluation data."""
import json
import os
import tempfile
import unittest

from tests import _helpers  # noqa: F401

try:
    import cv2
    import numpy as np
    import torch
    import evaluation
    import frame_prep
    import model_view
    from clip_sampler import ClipWindow
    from inference_core import build_model
    from model_inspect import explain_window
    from video_calibration import crop_note
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False


def _scene(x):
    """Grey 320x180 frame with one bright 30x40 block at column x."""
    f = np.full((180, 320, 3), 90, np.uint8)
    f[60:100, x : x + 30] = 230
    return f


@unittest.skipUnless(HAVE, "torch/numpy/cv2 not installed")
class CropRecordTests(unittest.TestCase):
    def test_debug_does_not_change_the_model_input(self):
        prev_rgb, _, prev_gray = frame_prep.prepare_for_model(_scene(40), None, run_person_detector=False)
        plain, meta, _ = frame_prep.prepare_for_model(_scene(70), prev_gray, run_person_detector=False)
        dbg = {}
        traced, meta2, _ = frame_prep.prepare_for_model(_scene(70), prev_gray, run_person_detector=False, debug=dbg)
        np.testing.assert_array_equal(plain, traced)
        self.assertEqual(meta, meta2)
        self.assertEqual(meta["method"], "motion_crop")
        self.assertEqual(dbg["mask"].shape, (180, 320))
        self.assertTrue(dbg["blobs"])
        x0, y0, side = dbg["crop"]
        self.assertTrue(0 <= x0 <= 40 + 70 and side >= int(180 * frame_prep.MIN_CROP_SIDE_FRAC))

    def test_no_motion_falls_back_to_centre_and_says_why(self):
        dbg = {}
        _, meta, _ = frame_prep.prepare_for_model(_scene(40), None, run_person_detector=False, debug=dbg)
        self.assertEqual(meta["method"], "center_crop")
        self.assertTrue(dbg["first_frame"])
        self.assertIsNone(dbg["chosen_box"])
        side = int(180 * 0.7)
        self.assertEqual(dbg["crop"], ((320 - side) // 2, (180 - side) // 2, side))

    def test_crop_note_is_relative_and_small(self):
        _, _, g = frame_prep.prepare_for_model(_scene(40), None, run_person_detector=False)
        dbg = {}
        frame = _scene(70)
        _, meta, _ = frame_prep.prepare_for_model(frame, g, run_person_detector=False, debug=dbg)
        note = crop_note(frame, meta, dbg, frame_no=7, t=0.5)
        self.assertEqual(note["frame"], 7)
        self.assertTrue(all(0 <= v <= 1 for v in note["crop"]))
        self.assertEqual(note["image"].shape[1], 256)
        self.assertEqual(note["mask"].shape, note["image"].shape[:2])

    def test_window_returns_extras_aligned_with_items(self):
        win = ClipWindow(n=16, fps=15)
        for i in range(20):
            win.add(i / 15, f"frame{i}", extra={"frame": i})
        s = win.sample()
        self.assertEqual([e["frame"] for e in s["extras"]], [int(x[5:]) for x in s["items"]])


@unittest.skipUnless(HAVE, "torch/numpy/cv2 not installed")
class RecorderContextTests(unittest.TestCase):
    def test_frames_stored_once_and_context_written(self):
        frames = [np.full((112, 112, 3), i, np.uint8) for i in range(16)]

        def notes(start):
            return [
                {"frame": start + i, "t": 0.0, "method": "motion_crop", "crop": [0, 0, 0.5, 0.5],
                 "image": np.zeros((9, 16, 3), np.uint8), "mask": np.zeros((9, 16), np.uint8)}
                for i in range(16)
            ]

        with tempfile.TemporaryDirectory() as root:
            r = model_view.RunRecorder(root, model_id="crowd")
            r.add(frames, notes(0))
            r.add(frames, notes(8))  # overlaps frames 8..15
            r.add(frames)  # no notes: window kept, context null
            r.finish()
            self.assertEqual(len(os.listdir(os.path.join(r.directory, "frames"))), 24)
            ctx = model_view.run_context(root, r.run_id)
            self.assertEqual(ctx["model_id"], "crowd")
            self.assertEqual(ctx["windows"][1][0], 8)
            self.assertIsNone(ctx["windows"][2])
            self.assertNotIn("image", ctx["frames"]["3"])
            self.assertTrue(model_view.run_file_path(root, r.run_id, "frames", 3))
            self.assertIsNone(model_view.run_file_path(root, r.run_id, "frames", 99))
            self.assertIsNone(model_view.run_file_path(root, r.run_id, "../frames", 3))
            self.assertIsNone(model_view.run_context(root, "../" + r.run_id))

    def test_strip_round_trip_is_exact(self):
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 256, (112, 112, 3), dtype=np.uint8) for _ in range(16)]
        back = model_view.load_strip(model_view.strip_png(frames))
        for a, b in zip(frames, back):
            np.testing.assert_array_equal(a, b)


@unittest.skipUnless(HAVE, "torch/numpy/cv2 not installed")
class ExplainTests(unittest.TestCase):
    def test_explain_shapes_and_no_weight_gradients(self):
        torch.manual_seed(0)
        model = build_model().eval()
        rng = np.random.default_rng(1)
        frames = [rng.integers(0, 256, (112, 112, 3), dtype=np.uint8) for _ in range(16)]
        r = explain_window(model, frames)
        self.assertTrue(0 <= r["score"] <= 1)
        self.assertEqual(len(r["importance"]), 16)
        self.assertEqual({p["id"] for p in r["probes"]}, {"still", "reversed", "slow", "mirrored", "grey"})
        for layer in ("layer3", "layer4"):
            g = r["gradcam"][layer]
            self.assertTrue(g["for_url"].startswith("data:image/jpeg;base64,"))
            self.assertEqual(len(g["for_per_frame"]), 16)
        self.assertEqual(r["gradcam"]["layer4"]["grid"], "2×7×7")
        self.assertTrue(all(p.grad is None for p in model.parameters()))


@unittest.skipUnless(HAVE, "torch/numpy/cv2 not installed")
class EvaluationTests(unittest.TestCase):
    def test_scores_load_per_model(self):
        if not evaluation.available():
            self.skipTest("evaluation/r8_scores.csv missing")
        new, old = evaluation.evaluation_data("crowd"), evaluation.evaluation_data("v3")
        self.assertEqual(len(new["rows"]), len(old["rows"]))
        self.assertIsNone(evaluation.evaluation_data("unknown"))
        test = [r for r in new["rows"] if r[0] == "test"]
        # R8 report: test set, threshold 0.60 -> recall 0.840, FPR 0.144
        tp = sum(1 for r in test if r[2] == 1 and r[5] >= 0.6)
        pos = sum(1 for r in test if r[2] == 1)
        fp = sum(1 for r in test if r[2] == 0 and r[5] >= 0.6)
        neg = len(test) - pos
        self.assertAlmostEqual(tp / pos, 0.840, places=3)
        self.assertAlmostEqual(fp / neg, 0.144, places=3)
        self.assertIsNone(evaluation.thumbnail("../../etc/passwd"))


if __name__ == "__main__":
    unittest.main()
