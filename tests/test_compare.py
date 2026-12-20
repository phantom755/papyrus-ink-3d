"""Pure-array tests for the optional pathway comparison."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import compare
from papyrus_ink import evaluation, fusion


class CompareTests(unittest.TestCase):
    def test_support_union(self):
        a = np.array([0, 0, 10, 23, 44], "u1").reshape(1, 1, -1)
        b = np.array([0, 27, 0, 46, 45], "u1").reshape(1, 1, -1)
        d = np.zeros_like(a)
        scores = compare.variants(a, b, d)
        np.testing.assert_equal(scores[..., 0], a)
        np.testing.assert_equal(scores[..., 1], b)
        np.testing.assert_equal(scores[..., 2].ravel(), [0, 27, 10, 34, 44])
        np.testing.assert_equal(scores[..., 3], fusion.combine(a, b, d))

    def test_measure_span(self):
        slab = np.zeros((20, 9), "u1")
        slab[0, 2:7:4] = [200, 160]
        slab[1, 1:4] = 190
        slab[2, 1:8] = 150
        info = compare.width(slab)
        self.assertEqual(info["n"], 2)
        self.assertEqual(info["cutoff"], 190)
        self.assertEqual(info["fraction_broad"], 0.5)
        self.assertEqual(info["mean_samples"], 2.5)
        self.assertIsNone(compare.width(slab * 0)["fraction_broad"])

    def test_simultaneous_samples(self):
        rng = np.random.default_rng(728)
        pred = rng.integers(0, 256, size=(8, 8, 8, 4), dtype="u1")
        data = {
            "c": np.array([[2, 3, 4], [5, 4, 3]], "f"),
            "norm": np.array([[1, 0, 0], [0, 1, 0]], "f"),
        }

        def read(index):
            return pred[tuple(slice(4 * i, 4 * i + 4) for i in index)]

        scores, _ = evaluation.sample_regions(data, read, [], 4, 2, channels=4)
        self.assertEqual(scores.shape, (2, 5, 4))
        for k in range(4):
            one, mask = evaluation.sample_points(
                data, lambda index, k=k: read(index)[..., k], 4, 2
            )
            np.testing.assert_equal(one, scores[..., k])
            self.assertTrue(mask.all())
        with self.assertRaises(ValueError):
            evaluation.sample_regions(data, read, [], 4, 2, channels=3)
        info = compare.measure(np.array([0, 255]), scores, 2)
        self.assertEqual(set(info), set(compare.METHODS))
        self.assertEqual(info["fused"]["points"], 2)

    def test_matched_marked_depth(self):
        slabs = np.zeros((4, 9, 4), "u1")
        slabs[0, 2::4] = 80
        slabs[0, 4, 2] = 50
        slabs[1, 0, 0:3] = 50
        slabs[2, 4, :] = 100
        y = np.array([255, 255, 0, 0])
        result = compare.measure(y, slabs, 4)
        for method in compare.METHODS:
            m = result[method]["matched_ink"]
            self.assertEqual(m["n"], 1)
            self.assertEqual(m["mean_abs_peak_offset"], 2.0)
            self.assertEqual(m["fraction_broad"], 1.0)
            self.assertEqual(m["central_mass"], 1.0)
        self.assertEqual(compare.matched_depth(slabs[..., 0], y > 260)["n"], 0)
        with self.assertRaises(ValueError):
            compare.matched_depth(slabs[..., 3], y > 127)

    def test_cache_and_empty_cube(self):
        class Branches:
            count = 0

            def branches(self, ct):
                self.count += 1
                return tuple(np.full((128,) * 3, v, dtype="u1") for v in (61, 71, 0))

        model = Branches()
        raw = np.zeros((260,) * 3, dtype="u1")
        with tempfile.TemporaryDirectory() as folder:
            reader = compare.read_predictions(raw, model, Path(folder))
            zero = reader((0, 0, 0))
            self.assertFalse(zero.any())
            self.assertEqual(model.count, 0)
            raw[229, 238, 246] = 64
            sample = reader((1, 1, 1))
            np.testing.assert_equal(sample[42, 12, 0], [61, 71, 66, 66])
            np.testing.assert_equal(sample, reader((1, 1, 1)))
            self.assertEqual(model.count, 1)
