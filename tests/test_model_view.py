"""Model choice and the frames-seen-by-the-model store."""
import os
import tempfile
import unittest

from tests import _helpers  # noqa: F401

try:
    import cv2
    import numpy as np
    import model_view
    from clip_sampler import ClipWindow
    from model_registry import ModelRegistry
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False


def _frames(offset=0):
    out = []
    for i in range(16):
        f = np.zeros((112, 112, 3), np.uint8)
        f[..., 0], f[..., 1], f[..., 2] = i + offset, 100, 200  # distinct R, G, B
        out.append(f)
    return out


def _decode(png):
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@unittest.skipUnless(HAVE, "torch/numpy/cv2 not installed")
class ModelViewTests(unittest.TestCase):
    def test_strip_is_pixel_exact_and_in_order(self):
        frames = _frames()
        strip = _decode(model_view.strip_png(frames))
        self.assertEqual(strip.shape, (112, 112 * 16, 3))
        for i, f in enumerate(frames):
            np.testing.assert_array_equal(strip[:, i * 112 : (i + 1) * 112], f)

    def test_live_buffer_since_eviction_and_reset(self):
        live = model_view.LiveModelView(maxlen=3)
        for i in range(5):
            live.add(_frames(i), {"raw_pct": i})
        res = live.since(0)
        self.assertEqual([w["seq"] for w in res["windows"]], [3, 4, 5])
        self.assertEqual([w["seq"] for w in live.since(4)["windows"]], [5])
        sid = res["stream_id"]
        self.assertIsNone(live.png(sid, 1))
        self.assertEqual(_decode(live.png(sid, 5))[0, 0, 0], 4)
        live.clear()
        self.assertIsNone(live.png(sid, 5))
        self.assertNotEqual(live.since(0)["stream_id"], sid)

    def test_run_recorder_paths_and_pruning(self):
        with tempfile.TemporaryDirectory() as root:
            runs = []
            for i in range(4):
                r = model_view.RunRecorder(root, keep=2)
                r.add(_frames())
                os.utime(r.directory, (1000 + i, 1000 + i))
                runs.append(r)
            self.assertEqual(sorted(os.listdir(root)), sorted(x.run_id for x in runs[-2:]))
            last = runs[-1].run_id
            self.assertTrue(model_view.run_window_path(root, last, 0))
            self.assertIsNone(model_view.run_window_path(root, last, 1))
            self.assertIsNone(model_view.run_window_path(root, "../" + last, 0))
            self.assertIsNone(model_view.run_window_path(root, last, -1))


@unittest.skipUnless(HAVE, "torch/numpy/cv2 not installed")
class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.old = os.environ.pop("SAFESPACE_MODEL", None)
        self.dir = tempfile.TemporaryDirectory()
        self.a = os.path.join(self.dir.name, "a.pth")
        self.b = os.path.join(self.dir.name, "b.pth")
        open(self.a, "w").close()
        open(self.b, "w").close()

    def tearDown(self):
        os.environ.pop("SAFESPACE_MODEL", None)
        if self.old is not None:
            os.environ["SAFESPACE_MODEL"] = self.old
        self.dir.cleanup()

    def _registry(self, choices):
        def loader(path, device=None):
            return object(), {"version": path, "name": "x", "path": path, "thresholds": {
                "alert_threshold": 0.6, "spike_threshold": 0.9, "score_history_len": 4}}
        return ModelRegistry(choices=choices, loader=loader)

    def test_default_switch_and_missing(self):
        missing = os.path.join(self.dir.name, "none.pth")
        reg = self._registry([("a", "A", self.a), ("b", "B", self.b), ("c", "C", missing)])
        self.assertEqual(reg.active_id, "a")
        reg.set_active("b")
        self.assertEqual(reg.get().id, "b")
        self.assertEqual(reg.get("a").id, "a")
        with self.assertRaises(KeyError):
            reg.set_active("c")
        self.assertEqual([m["available"] for m in reg.describe()["models"]], [True, True, False])

    def test_variant_shares_weights_and_changes_only_its_rule(self):
        os.environ["SAFESPACE_MODEL"] = self.b
        reg = self._registry([("b", "B", self.b), ("r", "R", self.b, {"suitable_fraction": 0.25})])
        self.assertEqual(reg.active_id, "b")
        plain, relaxed = reg.get("b"), reg.get("r")
        self.assertIs(plain.model, relaxed.model)
        self.assertNotIn("suitable_fraction", plain.thresholds)
        self.assertEqual(relaxed.thresholds["suitable_fraction"], 0.25)
        self.assertNotEqual(plain.version, relaxed.version)

    def test_sample_reports_share_of_well_framed_frames(self):
        win = ClipWindow(n=16, fps=15)
        for i in range(16):
            win.add(i / 15, i, suitable=i < 6)
        s = win.sample()
        self.assertAlmostEqual(s["suitable_ratio"], 6 / 16)
        self.assertFalse(s["suitable"])  # default rule still needs half

    def test_env_picks_the_starting_model(self):
        os.environ["SAFESPACE_MODEL"] = self.b
        reg = self._registry([("a", "A", self.a), ("b", "B", self.b)])
        self.assertEqual(reg.active_id, "b")

    def test_env_pointing_elsewhere_is_added(self):
        other = os.path.join(self.dir.name, "other.pth")
        os.environ["SAFESPACE_MODEL"] = other
        reg = self._registry([("a", "A", self.a)])
        self.assertEqual(reg.active_id, "custom")
        self.assertEqual(len(reg.describe()["models"]), 2)


if __name__ == "__main__":
    unittest.main()
