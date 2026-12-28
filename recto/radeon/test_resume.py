"""Verify the Radeon identity against the real streaming ledger on a tiny local example."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict
from output import InkVolume


class TestIdentity(unittest.TestCase):
    def test_signed_resume(self):
        shape = (8, 8, 8)
        region = ((0, 8),) * 3
        base = {"model": "fixture"}
        tag = {**base, **predict.identity()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result"
            fields = dict(weights=tag, overlap="gaussian-sigma48-step128")
            with InkVolume(path, shape, region, fields, False, m=8) as out:
                out.put((0, 0, 0), (slice(0, 8),) * 3, np.ones(shape, dtype=np.uint8))
                self.assertEqual(out.verify(), 1)
            with InkVolume(path, shape, region, fields, True, m=8) as out:
                self.assertTrue(out.done((0, 0, 0)))
                self.assertEqual(out.verify(), 1)
            edited = {**tag, "radeon/planes.py": "0" * 64}
            for other in (base, edited):
                with self.assertRaisesRegex(ValueError, "different scan"):
                    InkVolume(path, shape, region, dict(fields, weights=other), True, m=8)

    def test_planning_skips_weights_and_hardware(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vol = root / "ct"
            arr = zarr.open_array(str(vol), mode="w-", shape=(32, 32, 32),
                                  chunks=(16, 16, 16), dtype=np.uint8)
            arr[:] = 1
            axis = root / "axis.json"
            axis.write_text('{"control_points":[{"z":0,"y":16,"x":16}]}', encoding="utf-8")
            args = ["--volume", str(vol), "--umbilicus", str(axis), "--voxel-um", "9",
                    "--output", str(root / "ink"), "--device", "cpu"]
            with patch.object(predict, "load", side_effect=AssertionError("tried to load weights")):
                self.assertEqual(predict.main(args + ["--plan"]), 0)
                with self.assertRaisesRegex(RuntimeError, "ROCm"):
                    predict.main(args)
            self.assertFalse((root / "ink").exists())

    def test_stop_exit_code(self):
        with patch.object(predict.streaming, "run", side_effect=InterruptedError):
            self.assertEqual(predict.main(["--scroll", "0211", "--volume", "public", "--plan"]), 130)

    def test_factory_fails_closed(self):
        with patch.object(predict, "load", side_effect=AssertionError("tried to load weights")):
            with self.assertRaisesRegex(RuntimeError, "ROCm"):
                predict.factory("unused", torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
