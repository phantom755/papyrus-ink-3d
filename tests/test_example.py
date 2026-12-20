import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import example
from papyrus_ink import stream


class CT:
    shape = example.benchmark841.SHAPE

    def __init__(self, cube):
        self.cube = cube

    def __getitem__(self, slices):
        expected = tuple(slice(c - 96, c + 96) for c in example.CENTER)
        if slices != expected:
            raise ValueError("Incorrect example coordinates")
        return self.cube


class ExampleTests(unittest.TestCase):
    def test_reject_mismatched_inputs(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            with self.assertRaisesRegex(ValueError, "native"):
                example.prepare(folder, np.zeros((4, 4, 4), "u1"))
            with self.assertRaisesRegex(ValueError, "Different CT"):
                example.prepare(folder, CT(np.zeros((192,) * 3, "u1")))
            self.assertFalse((folder / "raw.npy").exists())

    def test_command_line_fixture_and_checks(self):
        raw = np.random.default_rng(312).integers(0, 256, (192,) * 3, dtype="u1")
        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(example, "INPUT_SHA256", example.digest(raw)),
        ):
            folder = Path(path)
            source = example.prepare(folder, CT(raw))
            with self.assertRaises(FileExistsError):
                example.prepare(folder, CT(raw))
            block = stream.read_tile(stream.open_source(source), (1, 1, 1))
            np.testing.assert_array_equal(block, raw)
            group = stream.prepare_output(
                folder / "out.zarr",
                source,
                example.SHAPE,
                ((128, 256),) * 3,
                9.366,
                False,
            )
            with self.assertRaisesRegex(ValueError, "unfinished"):
                example.verify(folder)
            group["0"][160, 160, 160] = 155
            group["done"][1, 1, 1] = 1
            stream.verify_complete(group)
            record = example.verify(folder)
            self.assertEqual(
                (record["nonzero"], record["at_least_128"], record["maximum"]),
                (1, 1, 155),
            )
            self.assertFalse(record["matches_recorded_bytes"])
            with self.assertRaisesRegex(ValueError, "Score bytes"):
                example.verify(folder, exact=True)
            group["0"][0, 0, 0] = 100
            with self.assertRaisesRegex(ValueError, "beyond"):
                example.verify(folder)
