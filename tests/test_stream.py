"""Fast I/O tests use an identity predictor so any coordinate error is visible."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import zarr

from papyrus_ink import stream


class TestStream(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "input.npy"
        self.out = self.root / "output.zarr"
        self.a = np.random.default_rng(651).integers(
            1, 256, (25, 35, 33), dtype=np.uint8
        )
        np.save(self.src, self.a)
        self.full = stream.ranges(self.a.shape, (None,) * 3)

    def output(self, bounds=None, resume=False):
        return stream.prepare_output(
            self.out,
            self.src,
            self.a.shape,
            bounds or self.full,
            9.362,
            resume,
            edge=16,
            halo=4,
        )

    @staticmethod
    def identity(x):
        return x.astype(np.float32) / 255

    def test_edge_and_last_short_tile(self):
        inp = stream.open_source(self.src)
        batch = stream.read_tile(inp, (0, 0, 0), 16, 4)
        np.testing.assert_array_equal(batch[4:, 4:, 4:], self.a[:12, :12, :12])
        self.assertFalse(batch[:4].any())
        result = self.output()
        summary = stream.run(inp, result, self.identity, log_every=0)
        self.assertEqual(summary["total"], 100)
        self.assertTrue(result.attrs["complete"])
        np.testing.assert_array_equal(stream.open_source(self.out)[:], self.a)
        np.testing.assert_array_equal(stream.open_source(self.out / "0")[:], self.a)

    def test_roi_on_global_grid(self):
        extent = ((7, 21), (9, 18), (4, 26))
        group = self.output(extent)
        stream.run(self.a, group, self.identity, log_every=0)
        expected = np.zeros_like(self.a)
        sl = (slice(7, 21), slice(9, 18), slice(4, 26))
        expected[sl] = self.a[sl]
        np.testing.assert_array_equal(group["0"][:], expected)

        def coordinate_sensitive(tile):
            return np.broadcast_to(np.arange(16)[None, None, :] / 15, tile.shape)

        self.out = self.root / "whole.zarr"
        whole = self.output()
        stream.run(self.a, whole, coordinate_sensitive, 0)
        self.out = self.root / "roi.zarr"
        part = self.output(extent)
        stream.run(self.a, part, coordinate_sensitive, 0)
        np.testing.assert_array_equal(whole["0"][sl], part["0"][sl])

    def test_interrupt_and_resume(self):
        group = self.output()
        state = {"n": 0}

        def fail(x):
            state["n"] += 1
            if state["n"] == 4:
                raise RuntimeError("interruption")
            return self.identity(x)

        with self.assertRaises(RuntimeError):
            stream.run(self.a, group, fail, 0)
        self.assertEqual(group["done"][:].sum(), 3)
        self.assertFalse(group.attrs["complete"])
        with self.assertRaises(FileExistsError):
            self.output()
        with self.assertRaises(ValueError):
            self.output(((0, 17), (0, 22), (0, 28)), resume=True)
        result = self.output(resume=True)
        counts = stream.run(self.a, result, self.identity, 0)
        self.assertEqual(counts["resumed"], 3)
        np.testing.assert_array_equal(result["0"][:], self.a)
        self.assertEqual(stream.run(self.a, result, self.identity, 0)["evaluated"], 0)

    def test_empty_cubes_are_zero(self):
        group = self.output()

        def fail(_):
            raise AssertionError("unnecessary inference")

        stats = stream.run(np.zeros_like(self.a), group, fail, 0)
        self.assertEqual(stats["evaluated"], 0)
        self.assertEqual(stats["constant"], 100)
        self.assertFalse(group["0"][:].any())

    def test_bad_bounds_dtype_physical_size_and_output(self):
        for pair in [(-1, 10), (5, 5), (13, 12), (0, 26)]:
            with self.assertRaises(ValueError):
                stream.ranges(self.a.shape, (pair, None, None))
        for spacing in (0.0, -1.0, np.nan, 2501 / 256):
            with self.assertRaises(ValueError):
                stream.check_spacing(spacing, 256)
        stream.check_spacing(9.362, 256)
        np.save(self.src, self.a.astype("uint16"))
        with self.assertRaises(ValueError):
            stream.open_source(self.src)
        group = self.output()
        with self.assertRaises(ValueError):
            stream.run(self.a, group, lambda x: np.full(x.shape, np.nan), 0)
        self.assertFalse(group["done"][:].any())

    def test_zarr_inputs_are_read_only(self):
        p = self.root / "scan.zarr"
        z = zarr.open_group(str(p), mode="w")
        z.create_dataset("0", data=self.a, chunks=(5, 4, 7), dimension_separator="/")
        inp = stream.open_source(p, 0)
        self.assertTrue(inp.read_only)
        np.testing.assert_array_equal(inp[:], self.a)


if __name__ == "__main__":
    unittest.main()
