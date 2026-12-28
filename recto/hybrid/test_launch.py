"""MIT. Check the live CLI, including resume after a damaged output block."""
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import json
import unittest

import numpy as np
import torch
import zarr

import launch
from test_cli import smoke


class Command(unittest.TestCase):
    def test_launch(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            d = Path(temp)
            axis = d / "axis.json"
            axis.write_text(json.dumps(dict(control_points=[dict(z=0, x=60, y=48)])), encoding="utf-8")
            data, out, stop = d / "source.zarr", d / "out.zarr", d / "pause"
            source = zarr.open_group(str(data), mode="w")
            shape = (260, 512, 124)
            src = source.create_dataset("0", dtype="u1", shape=shape, chunks=(128,)*3, dimension_separator="/")
            raw = np.random.default_rng(711).integers(1, 256, size=shape, dtype="u1")
            src[:] = raw
            argv = ["--volume", str(data), "--umbilicus", str(axis), "--voxel-um", "9.366",
                    "--device", "cpu", "--output", str(out), "--stop-file", str(stop),
                    "--z", "5:256", "--x", "4:111", "--log", "0", "--threads", "1"]
            budget = ["--overlap-mib", "64", "--host-mib", "256"]

            def invoke(flags, factory=smoke):
                return launch.run(launch.arguments(argv + flags), factory)

            plan = invoke(budget + ["--plan"])
            self.assertEqual(plan["scheduled_before_empty_skip"], 30)
            self.assertTrue(plan["overlap"]["stage"])
            self.assertEqual(plan["sum_transfer_bytes_if_fresh"], 256*2**20)
            device_plan = invoke(budget + ["--device-only", "--plan"])
            self.assertFalse(device_plan["overlap"]["stage"])
            self.assertEqual(device_plan["scheduled_before_empty_skip"], 36)
            self.assertEqual(device_plan["sum_transfer_bytes_if_fresh"], 0)
            self.assertFalse(out.exists())
            stop.touch()
            with self.assertRaises(InterruptedError):
                invoke(budget)
            self.assertFalse(out.exists())
            stop.unlink()
            with self.assertRaises(ValueError):
                invoke(["--host-mib", "1"])
            with self.assertRaises(ValueError):
                invoke(["--overlap-mib", "1"])
            with self.assertRaisesRegex(RuntimeError, "Radeon"):
                invoke(["--radeon"], None)

            count = 0

            def interrupt(directory, device):
                model, sig = smoke(directory, device)

                def wrapped(a, v):
                    nonlocal count
                    count += 1
                    result = model(a, v)
                    if count == 14:
                        stop.touch()
                    return result
                return wrapped, sig

            with self.assertRaises(InterruptedError):
                invoke(budget + ["--prefetch"], interrupt)
            self.assertTrue(out.is_dir())
            self.assertFalse(zarr.open_group(str(out), mode="r").attrs["complete"])
            stop.unlink()
            result = invoke(budget + ["--resume", "--prefetch"])
            self.assertEqual(result["verified"], 8)
            self.assertTrue(0 < result["staged_pairs"] < 8)
            self.assertEqual(result["restored_pairs"], result["staged_pairs"])
            expected = np.zeros_like(raw)
            roi = np.s_[5:256, :, 4:111]
            expected[roi] = raw[roi]
            group = zarr.open_group(str(out), mode="r+")
            self.assertTrue(group.attrs["complete"])
            np.testing.assert_array_equal(group["0"][:], expected)
            # A different memory budget is a scheduling change and does not invalidate the output.
            verified = invoke(["--resume"])
            self.assertEqual((verified["evaluated"], verified["verified"]), (0, 8))
            with self.assertRaisesRegex(ValueError, "different"):
                launch.base.run(launch.base.arguments(argv + ["--resume"]), smoke)
            with self.assertRaisesRegex(ValueError, "different"):
                invoke(["--resume", "--radeon"])
            with self.assertRaises(FileExistsError):
                invoke([])
            group["0"][150, 376, 53] = 0
            repair = invoke(["--resume"])
            self.assertEqual((repair["verified"], repair["output_blocks"], repair["evaluated"]), (8, 1, 8))
            np.testing.assert_array_equal(group["0"][:], expected)


if __name__ == "__main__":
    unittest.main()
