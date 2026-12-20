"""Local synthetic geometry, exclusions, chunk integrity and shard tests."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numcodecs import blosc

import benchmark
import benchmark841
from papyrus_ink import evaluation as ev
from papyrus_ink import exclusions
from papyrus_ink import reference841 as ref


class TestReference(unittest.TestCase):
    def test_identity_and_half_cell(self):
        a = np.arange(20).reshape(4, 5).astype("f")
        coords = np.array([[1.0, 2.0], [0.5, 1.5], [-0.1, 3.0]])
        result = ref.sample(a, coords)
        np.testing.assert_array_equal(result[:2], [7.0, 4.0])
        self.assertTrue(np.isnan(result[-1]))

    def test_counts(self):
        self.assertEqual(sum(benchmark841.COUNTS), 60_213)
        self.assertEqual(sum(map(len, ref.SEGMENTS.values())), 6)
        records = json.loads((benchmark.DOCS / "reference-0841.json").read_text())
        self.assertEqual(len(records), 48)
        self.assertEqual(len({row["file"] for row in records}), len(records))
        for row in records:
            self.assertTrue(row["file"].split("/")[0] in ref.SEGMENTS)
            self.assertNotIn("..", Path(row["file"]).parts)
            self.assertEqual(len(bytes.fromhex(row["sha256"])), 32)
            self.assertGreater(row["size"], 0)

    def test_mask_shards(self):
        shape = [512, 1024]
        codec = {
            "name": "sharding_indexed",
            "configuration": {
                "codecs": [{"name": "bytes"}, {"name": "blosc"}],
                "index_location": "end",
                "index_codecs": [{"name": "bytes"}, {"name": "crc32c"}],
                "chunk_shape": [512, 512],
            },
        }
        meta = {
            "shape": shape,
            "data_type": "uint8",
            "fill_value": 0,
            "codecs": [codec],
            "chunk_grid": {"configuration": {"chunk_shape": shape}},
        }
        chunk = np.zeros((512, 512), dtype=np.uint8)
        chunk[5, 11] = 255
        raw = blosc.compress(chunk, cname=b"zstd", clevel=1, shuffle=0)
        missing = 2**64 - 1
        index = np.array([missing, missing, 0, len(raw)], dtype="<u8")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "c/0").mkdir(parents=True)
            (folder / "zarr.json").write_text(json.dumps(meta))
            # The pinned whole-shard digest is verified outside annotation().
            (folder / "c/0/0").write_bytes(raw + index.tobytes() + bytes(4))
            rc = np.array([[5, 523], [5, 11], [5, 522], [5, 523]])
            self.assertEqual(
                ref.annotation(folder, rc).tolist(), [True, False, False, True]
            )
            self.assertEqual(ref.annotation(folder, rc[:0]).shape, (0,))
            with self.assertRaises(IndexError):
                ref.annotation(folder, np.array([[512, 0]]))
            index[3] += 8
            (folder / "c/0/0").write_bytes(raw + index.tobytes() + bytes(4))
            with self.assertRaises(ValueError):
                ref.annotation(folder, rc)
            with self.assertRaises(ValueError):
                exclusions.centers(folder / "zarr.json", "PHerc0841")

    def test_excludes_entire_slab(self):
        a = {
            "c": np.array([[384.0, 60.0, 60.0], [389.0, 60.0, 60.0]]),
            "norm": np.array([[1.0, 0.0, 0.0]] * 2),
        }

        def read(_):
            return np.broadcast_to(np.uint8(7), (128,) * 3)

        # Centers 320 and 448. One touches the expanded edge exactly and is
        # admissible. The first slab also samples another block that overlaps.
        score, ok = ev.sample_points(
            a, read, radius=4, development=[[280, 64, 64]], exclusion_radius=168
        )
        self.assertEqual(ok.tolist(), [False, True])
        self.assertTrue((score == 7).all())

    def test_native_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for y in (0, 1):
                folder = root / f"0/{y}"
                folder.mkdir(parents=True)
                np.full((128,) * 3, 60 + y, "u1").tofile(folder / "0")
            source = benchmark.PublicCT(root, benchmark841.RAW, benchmark841.SHAPE)
            self.assertEqual(source.shape, benchmark841.SHAPE)
            self.assertEqual(source[0:1, 126:129, 0:1].ravel().tolist(), [60, 60, 61])
