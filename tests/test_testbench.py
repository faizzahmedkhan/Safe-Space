"""Test bench store and verdicts (testbench.py)."""
import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime

from tests import _helpers  # noqa: F401

import testbench as tb

SETTINGS = {"target_fps": 15.0, "spike_threshold": 0.9, "alert_threshold": 0.6, "history_len": 4,
            "pad_seconds": 2.0, "merge_gap_seconds": 1.5, "suitable_fraction": 0.5, "overrides": []}
MODEL = {"id": "crowd", "label": "New crowd model", "version": "crowd@abc", "name": "crowd", "sha256_12": "abc"}


def ev(s, e, peak=0.95, trig="spike", clip=None):
    return {"start_sec": s, "end_sec": e, "peak_score": peak, "trigger": trig, "clip": clip}


def log(*pairs):
    """(time, raw, triggered) -> per-window log rows."""
    return [{"time_sec": t, "raw_score": r, "smoothed_avg": r, "triggered": trig, "trigger_reason": "",
             "suitable_for_model": True, "global_motion": False} for t, r, trig in pairs]


class VerdictTests(unittest.TestCase):
    def test_should_alert(self):
        gt = [{"start": 10.0, "end": 20.0}]
        hit = tb.verdict("alert", gt, {"events": [ev(8, 22)], "per_sample_log": log((9, .2, False), (12.5, .95, True))})
        self.assertEqual((hit["status"], hit["passed"]), ("detected", True))
        self.assertEqual(hit["covered_intervals"], 1)
        self.assertEqual(hit["first_alert_delay_sec"], 2.5)

        wrong_time = tb.verdict("alert", gt, {"events": [ev(40, 50)]})
        self.assertEqual((wrong_time["status"], wrong_time["passed"]), ("missed", False))
        self.assertEqual(wrong_time["extra_events"], [0])
        self.assertIn("1 alert(s) at other times", wrong_time["note"])

        none = tb.verdict("alert", gt, {"events": []})
        self.assertEqual(none["status"], "missed")

        extra = tb.verdict("alert", gt, {"events": [ev(9, 15), ev(60, 70)]})
        self.assertEqual((extra["status"], extra["hit_events"], extra["extra_events"]), ("detected", [0], [1]))
        self.assertIn("1 extra alert", extra["note"])

    def test_should_alert_without_ground_truth_seconds(self):
        v = tb.verdict("alert", [], {"events": [ev(1, 5)]})
        self.assertEqual((v["status"], v["passed"], v["covered_intervals"]), ("detected", True, None))

    def test_partial_coverage(self):
        gt = [{"start": 0, "end": 5}, {"start": 30, "end": 40}]
        v = tb.verdict("alert", gt, {"events": [ev(1, 4)]})
        self.assertEqual((v["status"], v["covered_intervals"]), ("detected", 1))
        self.assertIn("missed 1", v["note"])

    def test_should_stay_quiet_and_explore(self):
        self.assertEqual(tb.verdict("none", [], {"events": []})["status"], "quiet")
        fa = tb.verdict("none", [], {"events": [ev(1, 2), ev(5, 6)]})
        self.assertEqual((fa["status"], fa["passed"], fa["note"]), ("false_alarm", False, "2 false alarm(s)"))
        ex = tb.verdict("explore", [], {"events": [ev(1, 2)]})
        self.assertEqual((ex["status"], ex["passed"]), ("observed", None))


class ValidationTests(unittest.TestCase):
    def test_intervals(self):
        self.assertEqual(tb.parse_intervals('[[12, 20], {"start": 5, "end": 13}, [30, 99]]', duration=40),
                         [{"start": 5.0, "end": 20.0}, {"start": 30.0, "end": 40.0}])
        for bad in ('[[5, 3]]', '[[-1, 2]]', '[["a", 2]]', '{"x": 1}', 'not json', '[[1]]'):
            with self.assertRaises(ValueError, msg=bad):
                tb.parse_intervals(bad)
        with self.assertRaises(ValueError):
            tb.parse_intervals([[50, 60]], duration=40)

    def test_meta(self):
        m = tb.clean_meta({"title": "  Dog fight  ", "category": "animals", "expected": "alert",
                           "ground_truth": [[1, 2]], "source_url": "https://youtu.be/x"})
        self.assertEqual((m["title"], m["category"], m["description"]), ("Dog fight", "animals", ""))
        for bad in ({"title": ""}, {"title": "x", "category": "nope"}, {"title": "x", "expected": "maybe"},
                    {"title": "x", "source_url": "javascript:alert(1)"},
                    {"title": "x", "expected": "none", "ground_truth": [[1, 2]]},
                    {"title": "x" * 300}):
            with self.assertRaises(ValueError, msg=str(bad)):
                tb.clean_meta(bad)
        self.assertEqual(tb.clean_meta({"description": "seen"}, partial=True), {"description": "seen"})

    def test_ids(self):
        tid = tb.new_id("Dogs attack cat & kittens!", datetime(2026, 12, 8, 12, 30, 5))
        self.assertEqual(tid, "20261208_123005_dogs-attack-cat-kittens")
        self.assertTrue(tb.is_test_id(tid))
        for bad in ("", "../x", "a/b", "a..b", "-x", "x" * 101, None):
            self.assertFalse(tb.is_test_id(bad), bad)
        self.assertFalse(tb.is_file_name("../video.mp4"))


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="tb_test_")
        self.bench = tb.TestBench(os.path.join(self.root, "bench"))
        self.src = os.path.join(self.root, "src.mp4")
        with open(self.src, "wb") as f:
            f.write(b"not really a video")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def make(self, **meta):
        m = tb.clean_meta({"title": "Lobby dogs", "category": "animals", "expected": "alert", **meta})
        return self.bench.create(m, self.src, "Dog Fight.MP4", source_kind="upload", move=False,
                                 now=datetime(2026, 12, 8, 12, 0, 0))

    def run_record(self, run_id, events, model=MODEL):
        r = tb.build_run(run_id=run_id, model=model, settings=SETTINGS, native_fps=30.0, events=events,
                         per_sample_log=log((1, .2, False), (2, .95, True)), started=1_800_000_000.0,
                         finished=1_800_000_042.0, device="cpu", tester="Nafay")
        return r

    def test_create_fingerprints_and_keeps_source(self):
        rec = self.make()
        self.assertTrue(os.path.isfile(self.src))  # copied, not moved
        self.assertEqual(rec["video"]["stored_name"], "video.mp4")
        self.assertEqual(len(rec["video"]["sha256"]), 64)
        self.assertEqual(rec["video"]["bytes"], 18)
        self.assertEqual(rec["video"]["original_name"], "Dog Fight.MP4")
        second = self.make()
        self.assertEqual(second["test_id"], rec["test_id"] + "-2")

    def test_runs_are_graded_on_read_and_regraded_after_edits(self):
        rec = self.make(ground_truth=[[10, 20]])
        tid = rec["test_id"]
        rd = self.bench.run_dir(tid, "r1")
        os.makedirs(rd)
        with open(os.path.join(rd, "event01.mp4"), "wb") as f:
            f.write(b"x")
        run = self.run_record("r1", [ev(40, 50, clip="event01.mp4")])
        run["model_view"] = {"id": "20261208_120000_abcd1234", "count": 2}
        self.bench.add_run(tid, run)
        g = self.bench.graded(self.bench.load(tid))
        self.assertFalse(g["runs"][0]["model_view"]["available"])  # frames not on disk
        os.makedirs(os.path.join(rd, "model_view", "20261208_120000_abcd1234"))
        self.assertTrue(self.bench.graded(self.bench.load(tid))["runs"][0]["model_view"]["available"])
        self.assertEqual(g["runs"][0]["verdict"]["status"], "missed")
        self.assertTrue(g["runs"][0]["events"][0]["clip_available"])
        self.assertEqual(g["runs"][0]["stats"]["n_windows"], 2)
        self.assertEqual(g["runs"][0]["processing_sec"], 42.0)
        # The person corrects the ground truth: the same run is re-graded.
        self.bench.update_meta(tid, {"ground_truth": [[38, 55]]})
        self.assertEqual(self.bench.graded(self.bench.load(tid))["runs"][0]["verdict"]["status"], "detected")
        with self.assertRaises(ValueError):
            self.bench.update_meta(tid, {"expected": "none"})  # still has violent seconds
        self.bench.update_run(tid, "r1", "Alert matched the woman running, not the dogs.")
        self.assertIn("woman", self.bench.load(tid)["runs"][0]["observations"])
        with self.assertRaises(KeyError):
            self.bench.update_run(tid, "nope", "x")
        self.bench.delete_run(tid, "r1")
        self.assertFalse(os.path.isdir(rd))
        self.assertEqual(self.bench.load(tid)["runs"], [])

    def test_summaries_and_per_model_totals(self):
        quiet = self.make(title="Shop floor", category="crowd", expected="none")
        fight = self.make(title="Staged fight", category="staged_fight", expected="alert")
        other = {**MODEL, "id": "v3", "label": "Current model (v3)"}
        self.bench.add_run(quiet["test_id"], self.run_record("a", [ev(1, 2)], model=other))   # v3 false alarm
        self.bench.add_run(quiet["test_id"], self.run_record("b", []))                         # crowd quiet
        self.bench.add_run(fight["test_id"], self.run_record("c", [ev(1, 2)]))                 # crowd detected
        os.makedirs(os.path.join(self.bench.root, "tb_tmpdir"))                                 # ignored
        with open(os.path.join(self.bench.root, "broken.txt"), "w") as f:
            f.write("ignored")
        s = self.bench.summaries()
        self.assertEqual(len(s["tests"]), 2)
        by = {m["model_id"]: m for m in s["by_model"]}
        self.assertEqual((by["v3"]["tests"], by["v3"]["false_alarm"], by["v3"]["failed"]), (1, 1, 1))
        self.assertEqual((by["crowd"]["tests"], by["crowd"]["passed"], by["crowd"]["quiet"], by["crowd"]["detected"]),
                         (2, 2, 1, 1))
        row = next(t for t in s["tests"] if t["title"] == "Shop floor")
        self.assertEqual(row["latest"]["status"], "quiet")
        self.assertEqual([r["status"] for r in row["runs"]], ["false_alarm", "quiet"])

    def test_unreadable_record_does_not_hide_others(self):
        good = self.make(title="Good")
        bad = self.make(title="Bad")
        with open(os.path.join(self.bench.root, bad["test_id"], tb.RECORD), "w") as f:
            f.write("{oops")
        self.assertEqual([t["test_id"] for t in self.bench.summaries()["tests"]], [good["test_id"]])

    def test_paths_are_confined(self):
        rec = self.make()
        self.assertIsNone(self.bench.clip_path(rec["test_id"], "r1", "../test.json"))
        self.assertIsNone(self.bench.load("../bench"))
        with self.assertRaises(ValueError):
            self.bench.run_dir(rec["test_id"], "../../x")
        self.bench.delete(rec["test_id"])
        with self.assertRaises(KeyError):
            self.bench.delete(rec["test_id"])


if __name__ == "__main__":
    unittest.main()
