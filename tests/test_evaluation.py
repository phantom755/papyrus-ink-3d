"""Test spatial exclusion, scoring and grouping without any scroll data."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import benchmark
from papyrus_ink import evaluation as ev


class TestEvaluation(unittest.TestCase):
    def test_ties_and_order(self):
        y = np.array([True, False, True, False])
        seen = ev.metrics(y, np.array([2, 2, 3, 0], dtype=np.uint8))
        # The higher positive beats both negatives. The lower wins once and ties once.
        self.assertAlmostEqual(seen["roc_auc"], 0.875)
        self.assertAlmostEqual(seen["average_precision"], 0.5 + 1 / 3)
        self.assertEqual(
            ev.metrics(y, np.zeros(4)), {"roc_auc": 0.5, "average_precision": 0.5}
        )
        self.assertEqual(ev.metrics(y, y)["roc_auc"], 1.0)
        self.assertEqual(ev.metrics(y, ~y)["roc_auc"], 0.0)
        with self.assertRaises(ValueError):
            ev.metrics(y[:1], np.array([1]))

    def test_supported_and_unsupported(self):
        slabs = np.array([[1, 0, 12], [1, 2, 0], [0, 0, 0], [0, 0, 0]], dtype=np.uint8)
        y = np.array([255, 0, 255, 0], dtype=np.uint8)
        row = ev.summarize(y, slabs, 1)
        self.assertEqual(row["supported"], 0.5)
        self.assertEqual(row["supported_only_max"]["roc_auc"], 1)
        self.assertEqual(row["max_score"]["roc_auc"], 0.625)
        self.assertEqual(row["supported_positives"], 0.5)
        self.assertEqual(row["supported_negatives"], 0.5)
        self.assertEqual(ev.summarize(y, slabs, 0)["supported"], 0.25)
        with self.assertRaises(ValueError):
            ev.summarize(y, slabs, 2)

    def test_crossing_tile_and_exclusion(self):
        a = {
            "c": np.array([[383.6, 50, 50], [400, 55, 60]], "f"),
            "norm": np.array([[1, 0, 0], [0, 0, 1]], "f"),
        }
        called = []

        def reader(index):
            called.append(index)
            return np.broadcast_to(np.uint8(index[0]), (128,) * 3)

        # Centers 320 and 448. The second just touches a 256-voxel pilot tile.
        out, keep = ev.sample_points(a, reader, radius=1, development=[[224, 64, 64]])
        np.testing.assert_array_equal(out, [[2, 3, 3], [3, 3, 3]])
        np.testing.assert_array_equal(keep, [False, True])
        self.assertCountEqual(called, [(2, 0, 0), (3, 0, 0)])
        with self.assertRaises(ValueError):
            ev.sample_points(a, lambda index: None, radius=0)

    def test_independent_groups_and_exact_window_margin(self):
        calls = []

        def reader(index):
            calls.append(index)
            return np.broadcast_to(np.uint8(index[0]), (128,) * 3)

        a = {
            "c": np.array([[300, 50, 50], [400, 50, 50], [540, 50, 50]], "f"),
            "norm": np.array([[1, 0, 0]] * 3, "f"),
        }
        # Centers 320, 448 and 576. An exact separation of 168 is sufficient.
        scores, (pilot, surface) = ev.sample_regions(
            a, reader, [([[224, 64, 64]], 224), ([[616, 64, 64]], 168)]
        )
        self.assertEqual(scores.shape, (3, 13))
        np.testing.assert_array_equal(pilot, [False, True, True])
        np.testing.assert_array_equal(surface, [True, True, False])
        self.assertEqual(len(calls), 3)

    def test_projection_order_consistent_with_global_points(self):
        rng = np.random.default_rng(598)
        arr = rng.integers(0, 256, size=(24, 24, 24), dtype="u1")
        a = {
            "c": rng.uniform(4, 18, (200, 3)).astype("f"),
            "norm": ev.unit(rng.normal(size=(200, 3)).astype("f")),
        }

        def reader(index):
            return arr[tuple(slice(i * 4, i * 4 + 4) for i in index)]

        out, keep = ev.sample_points(a, reader, core=4, radius=3)
        self.assertTrue(keep.all())
        for j in range(7):
            pos = np.floor(a["c"] + (j - 3) * a["norm"] + 0.5).astype(int)
            np.testing.assert_array_equal(out[:, j], arr[tuple(pos.T)])

    def test_reference_cache_checks_existing_files(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "a"
            file.write_bytes(b"abc")
            with self.assertRaises(ValueError):
                benchmark.download("", file, 5)
            with self.assertRaises(ValueError):
                benchmark.download("", file, 3, "wrong")
            benchmark.download(
                "",
                file,
                3,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
