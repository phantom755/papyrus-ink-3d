"""Offline tests for the optional Radeon backend. No scans or model weights required."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from torch import nn

import planes
import predict


@torch.inference_mode()
def compare(device="cpu"):
    torch.manual_seed(98027)
    dtype = torch.float64 if device == "cpu" else torch.float32
    count, worst = 0, 0.0
    for k, stride in ((1, 1), (1, 2), (3, 1), (3, 2), (2, 2)):
        cls = nn.ConvTranspose3d if k == 2 else nn.Conv3d
        for bias in (False, True):
            ref = cls(4, 6, k, stride=stride, padding=int(k == 3), bias=bias).to(device, dtype)
            for depth in (1, 2, 5, 16):
                opt = planes.Expand2(ref) if k == 2 else planes.PlaneConv(ref, depth)
                for shape in ((2, 4, 7, 8, 9), (1, 4, 6, 11, 10), (2, 4, 1, 3, 2)):
                    for layout in (torch.contiguous_format, torch.channels_last_3d):
                        x = torch.randn(shape, device=device, dtype=dtype)
                        x[0, 2, 0, 0, 0] = 5.0
                        x[-1, 0, -1, -1, -1] = -5.0
                        x = x.contiguous(memory_format=layout)
                        a, b = ref(x), opt(x)
                        torch.testing.assert_close(a, b, rtol=0, atol=1e-11 if device == "cpu" else 1e-4)
                        worst = max(worst, float((a - b).abs().max()))
                        count += 1
    print(f"{device} checked {count} layer outputs. Maximum absolute error {worst:.3g}.")
    return count, worst


class TestPlanes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_kernels(self):
        self.assertEqual(compare()[0], 240)

    def test_shared_modules_and_complete_norm(self):
        layer = nn.Conv3d(3, 3, 3, padding=1)
        norm = nn.InstanceNorm3d(3)
        model = nn.Sequential(layer, norm, layer).double().eval().requires_grad_(False)
        x = torch.randn(2, 3, 9, 8, 7, dtype=torch.float64)
        expected = model(x)
        self.assertEqual(planes.convert(model, 2), 1)
        self.assertIs(model[0], model[2])
        self.assertIs(model[1], norm)
        self.assertFalse(model[0].training)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=1e-10)

    def test_reject_unsupported(self):
        for layer in (nn.Conv3d(2, 2, 3), nn.Conv3d(2, 2, 3, padding=1, groups=2),
                      nn.Conv3d(2, 2, 3, padding=1, dilation=2),
                      nn.Conv3d(2, 2, 3, padding=1, padding_mode="replicate"),
                      nn.Conv3d(2, 2, 3, padding=1, stride=(1, 1, 2)),
                      nn.ConvTranspose3d(2, 2, 2, stride=1),
                      nn.ConvTranspose3d(2, 2, 2, stride=2, output_padding=1)):
            first = nn.Conv3d(2, 2, 1)
            model = nn.Sequential(first, layer).eval().requires_grad_(False)
            with self.assertRaises(ValueError):
                planes.convert(model, 2)
            self.assertIs(model[0], first)
            self.assertIs(model[1], layer)

    def test_training_guard_and_bounds(self):
        model = nn.Sequential(nn.Conv3d(3, 3, 1))
        with self.assertRaises(ValueError):
            planes.convert(model, 4)
        model.eval()
        with self.assertRaises(ValueError):
            planes.convert(model, 4)
        model.requires_grad_(False)
        for planes_in_call in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                planes.convert(model, planes_in_call)

    def test_backend_identity(self):
        with self.assertRaises(RuntimeError):
            predict.check_device(torch.device("cpu"))
        tag = predict.identity()
        self.assertEqual(set(tag), {"radeon/predict.py", "radeon/planes.py"})
        self.assertTrue(all(len(s) == 64 for s in tag.values()))


if __name__ == "__main__":
    if sys.argv[1:] == ["--gpu"]:
        predict.check_device(torch.device("cuda"))
        compare("cuda")
    else:
        unittest.main()
