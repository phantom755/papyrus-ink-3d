"""The private review must show the exact scored locations and peak bytes."""

import base64
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from papyrus_ink import review


def decode(text):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(text))))


class TestReview(unittest.TestCase):
    def setUp(self):
        self.rc = np.array([[4, 6], [8, 6], [4, 8], [8, 10]])
        self.a = {"rc": self.rc, "y": np.array([0, 1, 128, 255], "u1")}
        self.s = np.zeros((4, 13, 4), "u1")
        self.s[0, [1, 2, 6, 8], 3] = [250, 200, 199, 160]
        self.s[1, [3, 8, 11], 3] = [255, 203, 240]
        self.s[2, [4, 5], 3] = [200, 159]
        self.s[:, :, 0] = 220

    def test_coded_bytes(self):
        (panel,) = review.panels("1447", "w058", self.a, self.s, 4)
        self.assertEqual(panel["origin"], (4, 6))
        self.assertEqual(panel["shape"], (3, 3))
        self.assertEqual(panel["count"], 4)
        self.assertEqual(panel["positive"], 2)
        mask, first, second, _, fused = map(decode, panel["images"])
        self.assertEqual(np.count_nonzero(mask[..., 2]), 4)
        self.assertEqual(mask[0, 1, 0], 255)
        self.assertEqual(mask[0, 0, 0], 0)
        self.assertEqual(first[0, 1, 0], 220)
        self.assertEqual(second[2, 2, 0], 0)
        np.testing.assert_equal(fused[0, 0], [200, 6, 255])
        np.testing.assert_equal(fused[2, 0], [255, 0, 255])
        np.testing.assert_equal(fused[0, 1], [200, 0, 255])
        np.testing.assert_equal(fused[2, 2], [0, 0, 255])
        np.testing.assert_equal(fused[1, 1], [0, 0, 0])

    def test_window_assignment(self):
        name = next(iter(review.SEGMENTS))
        offsets = [(312, 624), (415, 727), (416, 624), (623, 623)]
        panels = review.panels(
            "0841", name, dict(self.a, rc=np.array(offsets)), self.s, 4
        )
        self.assertEqual([p["count"] for p in panels], [2, 1, 1])
        self.assertEqual(decode(panels[2]["images"][0])[103, 103, 0], 255)
        with self.assertRaises(ValueError):
            review.panels("0841", name, self.a, self.s, 4)

    def test_reject_wrong_geometry(self):
        for rc in (self.rc * 0, self.rc + 1):
            with self.assertRaises(ValueError):
                review.panels("1447", "w060", dict(self.a, rc=rc), self.s, 4)
        with self.assertRaises(ValueError):
            review.panels("1447", "w060", self.a, self.s, 7)
        with self.assertRaises(ValueError):
            review.panels("1447", "w060", self.a, self.s[:, :, :2], 3)

    def test_private_file(self):
        panels = review.panels("1447", "w058", self.a, self.s, 5)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "compare.html"
            review.write(dest, "1447", panels)
            text = dest.read_text(encoding="utf-8")
            self.assertNotIn("/*PANELS*/", text)
            self.assertIn(panels[0]["images"][2], text)
            self.assertIn("default-src 'none'", text)
            self.assertNotIn("https://", text)
            with self.assertRaises(FileExistsError):
                review.write(dest, "1447", panels)
