import unittest

import numpy as np

from papyrus_ink import fusion


class TestFusion(unittest.TestCase):
    def test_shared_endpoint_and_ramp(self):
        a = np.full((1, 1, 4), 100, np.uint8)
        b = np.full_like(a, 200)
        d = np.array([0, 64, 128, 192], np.uint8).reshape(a.shape)
        np.testing.assert_array_equal(
            fusion.combine(a, b, d).ravel(), [150, 150, 125, 100]
        )

    def test_no_new_support_or_wraparound(self):
        a = np.zeros((7, 7, 7), np.uint8)
        b = a.copy()
        d = a.copy()
        a[0, 0, 0] = 190
        b[2, 2, 2] = b[3, 2, 2] = b[6, 6, 6] = 150
        out = fusion.combine(a, b, d)
        self.assertEqual(out[0, 0, 0], 190)
        self.assertEqual(out[2, 2, 2], 99)
        self.assertEqual(out[3, 2, 2], 150)
        self.assertEqual(out[6, 6, 6], 150)
        self.assertEqual(np.count_nonzero(out), 4)

    def test_fallback_at_the_fringe(self):
        a = np.zeros((1, 1, 3), np.uint8)
        b = np.full_like(a, 180)
        d = np.array([64, 128, 192], np.uint8).reshape(a.shape)
        np.testing.assert_array_equal(fusion.combine(a, b, d).ravel(), [180, 135, 90])

    def test_shapes_and_types(self):
        a = np.zeros((3, 3, 3), np.uint8)
        for bad in (a.astype(float), a[0], a[1:]):
            with self.assertRaises(ValueError):
                fusion.combine(a, bad, a)

    def test_no_input_mutation(self):
        rng = np.random.default_rng(450)
        inputs = [rng.integers(0, 255, (12,) * 3, dtype="u1") for _ in range(3)]
        copies = [x.copy() for x in inputs]
        out = fusion.combine(*inputs)
        np.testing.assert_array_equal(out, fusion.combine(*copies))
        for a, b in zip(inputs, copies, strict=True):
            np.testing.assert_array_equal(a, b)
