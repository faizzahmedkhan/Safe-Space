"""Pure parts of the phone screen bridge."""
import unittest

from tests import _helpers  # noqa: F401

import screen_bridge as bridge


class BridgeTests(unittest.TestCase):
    def test_split_across_chunks(self):
        a, b = b"\xff\xd8one\xff\xd9", b"\xff\xd8two\xff\xd9"
        stream = a + b
        for cut in range(len(stream) + 1):
            first, rest = bridge.split_jpegs(stream[:cut])
            second, tail = bridge.split_jpegs(rest + stream[cut:])
            self.assertEqual(first + second, [a, b], cut)

    def test_filter(self):
        self.assertEqual(bridge.video_filter(None, 640), "scale='min(640,iw)':-2")
        self.assertTrue(bridge.video_filter("0,10,100,40", 640).startswith("crop=iw*1.0:ih*0.4:iw*0.0:ih*0.1,"))
        for bad in ("1,2,3", "0,0,101,10", "-1,0,10,10", "0,0,0,10"):
            with self.assertRaises(ValueError):
                bridge.video_filter(bad, 640)


if __name__ == "__main__":
    unittest.main()
