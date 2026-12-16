import json
import os
import tempfile
import unittest

from tests import _helpers  # noqa: F401
from activity import ActivityLog


class ActivityLogTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "activity.jsonl")

    def tearDown(self):
        self.dir.cleanup()

    def test_survives_restart_newest_first_and_pages(self):
        a = ActivityLog(self.path)
        for i in range(5):
            a.add("camera_connected", camera=f"c{i}", clip=None)
        b = ActivityLog(self.path)
        got = b.recent(2)
        self.assertEqual([e["camera"] for e in got], ["c4", "c3"])
        self.assertNotIn("clip", got[0])
        self.assertEqual([e["camera"] for e in b.recent(2, before=got[-1]["id"])], ["c2", "c1"])
        self.assertEqual(b.add("camera_removed")["id"], 6)

    def test_bad_lines_are_skipped_and_file_is_capped(self):
        a = ActivityLog(self.path)
        for _ in range(10):
            a.add("camera_connected")
        with open(self.path, "a") as f:
            f.write('{"id": 11, "eve')
        b = ActivityLog(self.path, max_entries=4)
        self.assertEqual([e["id"] for e in b.recent()], [10, 9, 8, 7])
        with open(self.path) as f:
            self.assertEqual(len([json.loads(x) for x in f]), 4)

    def test_unknown_event_is_refused(self):
        with self.assertRaises(ValueError):
            ActivityLog(self.path).add("typo")


if __name__ == "__main__":
    unittest.main()
