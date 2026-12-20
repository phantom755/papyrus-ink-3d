"""Check ordering, rotation, nearest peaks, support boundaries and rejected inputs."""

import unittest

import numpy as np

from papyrus_ink import trace


class TestTrace(unittest.TestCase):
    def test_direction(self):
        sheet = np.zeros((24,) * 3, "f")
        for axis in range(3):
            x = np.moveaxis(sheet.copy(), 0, axis)
            np.moveaxis(x, axis, 0)[8:11] = 1
            self.assertEqual(trace.direction(x), (axis, (0, 0)))

    def test_bad_arguments(self):
        for invalid in (
            np.empty((28, 28)),
            np.zeros((12,) * 3),
            np.empty((18, 17, 18)),
            np.full((16,) * 3, 1.1),
            np.full((16,) * 3, np.nan),
        ):
            with self.assertRaises(ValueError):
                trace.owners(invalid)
        with self.assertRaises(ValueError):
            trace.owners(np.zeros((16,) * 3), min_size=0)
        with self.assertRaises(ValueError):
            trace.sheets(np.empty((16,) * 3), np.empty((20,) * 3))

    @unittest.skipUnless(trace.NATIVE.is_file(), "build the local Rust library")
    def test_blank_and_speck(self):
        p = np.zeros((32,) * 3, "f")
        self.assertFalse(trace.owners(p).any())
        p[7:12, 3:5, 1:5] = 1
        self.assertFalse(trace.owners(p).any())

    @unittest.skipUnless(trace.NATIVE.is_file(), "build the local Rust library")
    def test_parallel_sheet_contact(self):
        p = np.zeros((48,) * 3, "f")
        p[:, :, 12:15] = 0.98
        p[:, :, 19:22] = 0.93
        p[20:25, 20:25, 15:19] = 0.6
        for axis in range(3):
            x = np.moveaxis(p, 2, axis)
            owners = trace.owners(x)
            a = np.moveaxis(owners, axis, 2)
            self.assertEqual(a.max(), 2)
            self.assertFalse(a[:, :, 0].any())
            self.assertTrue((a[:, :, 13] != a[:, :, 20]).all())
            self.assertTrue((a[:, :, 13] > 0).all())
            self.assertTrue((a[:, :, 20] > 0).all())
            self.assertFalse((owners[x < 0.2] > 0).any())
            np.testing.assert_array_equal(owners, trace.owners(x))

    @unittest.skipUnless(trace.NATIVE.is_file(), "build the local Rust library")
    def test_slanted_sheet(self):
        r, c, z = np.indices((48,) * 3)
        p = np.exp(-0.5 * ((z - 7 - r * 0.24 - c * 0.32) / 1.2) ** 2).astype("f")
        ids = trace.owners(p)
        self.assertEqual(ids.max(), 1)
        peak = np.argmax(p, axis=2)
        self.assertTrue((ids[r[:, :, 0], c[:, :, 0], peak] > 0).all())
