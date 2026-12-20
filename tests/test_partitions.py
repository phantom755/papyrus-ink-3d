"""Functional tests of separate writers on disjoint global Z chunks."""

import contextlib
import io
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import zarr

from papyrus_ink import stream
from papyrus_ink.__main__ import main


class TestPartitions(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.folder = Path(context.name)
        self.source = self.folder / "source.npy"
        self.out = self.folder / "scores.zarr"
        self.data = np.random.default_rng(3817).integers(
            1, 254, (48, 15, 35), dtype=np.uint8
        )
        self.data[20:36] = 0
        np.save(self.source, self.data)
        self.box = ((11, 45), (2, 14), (4, 33))

    def group(self, resume=False, shards=3, model_id="default"):
        return stream.prepare_output(
            self.out,
            self.source,
            self.data.shape,
            self.box,
            9.36,
            resume,
            edge=16,
            halo=4,
            shards=shards,
            model_id=model_id,
        )

    @staticmethod
    def infer(cube):
        return cube.astype("f") / 255

    def test_parallel_roi_is_identical(self):
        group = self.group()
        self.assertEqual(group["done"].chunks[0], 1)

        def one(worker):
            return stream.run(self.data, self.group(True), self.infer, 0, shard=worker)

        with ThreadPoolExecutor(3) as pool:
            summaries = list(pool.map(one, [2, 0, 1]))
        self.assertFalse(group.attrs["complete"])
        self.assertEqual(sum(x["total"] for x in summaries), 50)
        self.assertGreater(sum(x["constant"] for x in summaries), 0)
        self.assertEqual(stream.verify_complete(group), 50)
        self.assertTrue(group.attrs["complete"])
        expected = np.zeros_like(self.data)
        sl = tuple(slice(*r) for r in self.box)
        expected[sl] = self.data[sl]
        np.testing.assert_array_equal(group["0"][:], expected)
        self.assertEqual(one(1)["evaluated"], 0)

    def test_finalization_and_resumption(self):
        group = self.group()
        stream.run(self.data, group, self.infer, 0, shard=0)
        with self.assertRaises(RuntimeError):
            stream.verify_complete(group)
        self.assertFalse(group.attrs["complete"])
        state = {"count": 0}

        def flaky(cube):
            if state["count"] == 3:
                raise RuntimeError("test")
            state["count"] += 1
            return self.infer(cube)

        with self.assertRaises(RuntimeError):
            stream.run(self.data, group, flaky, 0, shard=1)
        self.assertEqual(
            stream.run(self.data, self.group(True), self.infer, 0, shard=1)["resumed"],
            3,
        )
        stream.run(self.data, self.group(True), self.infer, 0, shard=2)
        self.assertEqual(stream.verify_complete(group), 50)

    def test_invalid_partition_or_model(self):
        for count in [0, 6]:
            with self.assertRaises(ValueError):
                self.group(shards=count)
        self.assertFalse(self.out.exists())
        g = self.group()
        for index in [None, -1, 3]:
            with self.assertRaises(ValueError):
                stream.run(self.data, g, self.infer, 0, shard=index)
        with self.assertRaises(ValueError):
            self.group(True, shards=2)
        with self.assertRaises(ValueError):
            self.group(True, model_id="different")

    def test_cli_orchestration(self):
        np.save(self.source, np.zeros((260, 4, 6), "u1"))
        common = [
            "papyrus_ink",
            str(self.source),
            str(self.out),
            "--voxel-um",
            "9.36",
            "--shards",
            "2",
        ]

        def runcli(*flags):
            with (
                patch.object(sys, "argv", common + list(flags)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main()

        with self.assertRaises(FileNotFoundError):
            runcli("--shard", "0")
        with self.assertRaises(ValueError):
            runcli("--shard", "2")
        with self.assertRaises(ValueError):
            runcli()
        runcli("--initialize")
        with self.assertRaises(FileExistsError):
            runcli("--initialize")
        with self.assertRaises(RuntimeError):
            runcli("--finalize")
        with self.assertRaises(ValueError):
            runcli("--finalize", "--device", "cpu")
        g = zarr.open_group(str(self.out), mode="r+")
        src = stream.open_source(self.source)
        for i in range(2):
            stream.run(src, g, self.infer, 0, shard=i)
        runcli("--finalize")
        self.assertTrue(zarr.open_group(str(self.out), mode="r").attrs["complete"])


if __name__ == "__main__":
    unittest.main()
