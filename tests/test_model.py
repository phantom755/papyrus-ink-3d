"""CPU checks for the model primitives. No checkpoint downloads are needed."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from papyrus_ink import crop, weights
from papyrus_ink.bounded import Bounded, optimize
from papyrus_ink.geometry import samples


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(28)
        torch.set_num_threads(2)

    def test_slabwise_kernel_matches_full_convolution(self):
        for stride in (1, 2, (2, 1, 2)):
            for z in (12, 13):
                x = torch.randn(2, 4, z, 11, 13)
                c = nn.Conv3d(4, 8, 3, stride=stride, padding=1, groups=2)
                with torch.inference_mode():
                    torch.testing.assert_close(
                        Bounded(c, 300)(x), c(x), rtol=1.0e-5, atol=1.0e-6
                    )

    def test_shared_references_remain_shared(self):
        conv = nn.Conv3d(1, 1, 3, padding=1)
        net = nn.ModuleList([conv, conv, nn.Conv3d(1, 1, 1)])
        optimize(net, 300)
        self.assertIs(net[0], net[1])
        self.assertIsInstance(net[2], nn.Conv3d)

    def test_quantile_normalization_is_per_stack(self):
        a = torch.randn(1, 17, 11, 19) * 27 + 100
        b = torch.randn_like(a) * 100 + 3000
        combined = crop.standardize(torch.cat((a, b)))
        torch.testing.assert_close(combined[:1], crop.standardize(a), atol=0, rtol=0)
        flat = crop.standardize(torch.ones_like(a) * 77)
        self.assertTrue(torch.all(flat == 0))

    def test_trilinear_zyx_sampling_and_clamping(self):
        rng = np.random.default_rng(77)
        raw = rng.integers(0, 256, size=(20,) * 3, dtype=np.uint8)
        group = []
        for _ in range(3):
            normal = rng.normal(size=(8, 8, 3)).astype("f")
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
            group.append(
                SimpleNamespace(
                    size=8,
                    normal=normal,
                    surface=rng.uniform(-3, 23, (8, 8, 3)).astype("f"),
                )
            )
        result = crop.reslice(torch.from_numpy(raw), group).numpy()
        for f, vol in zip(group, result, strict=True):
            reference = np.stack(
                [samples(raw, f.surface + i * f.normal) for i in range(-10, 9)]
            )
            np.testing.assert_allclose(vol, reference, rtol=1.0e-5, atol=0.0008)

    def test_only_supported_points_are_lifted(self):
        out = np.zeros((5,) * 3, "f")
        f = SimpleNamespace(
            pts=np.array([[1, 2, 1], [2, 3, 2], [2, 4, 3]]),
            uv=np.array([[0, 0], [1, 0], [2, 1]], "f"),
            resid=np.array([-0.5, 1.0, 3.0]),
        )
        score = np.zeros((3, 3), "f")
        score[1, 0] = np.log(3.0)
        crop.paint(out, f, score)
        self.assertEqual(np.count_nonzero(out), 2)
        self.assertAlmostEqual(float(out[1, 2, 1]), 0.5)
        self.assertAlmostEqual(
            float(out[2, 3, 2]), 0.75, delta=np.finfo(np.float32).eps
        )

    def test_input_contract_and_constant_shortcut(self):
        model = object.__new__(crop.InkModel)
        with self.assertRaises(TypeError):
            model(np.zeros((192,) * 3, dtype=np.uint16))
        with self.assertRaises(ValueError):
            model(np.zeros((192, 192, 191), dtype=np.uint8))
        z = model(np.zeros((192,) * 3, dtype=np.uint8))
        self.assertFalse(z.any())

    def test_verify_missing_truncated_and_altered_files(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.pth"
            item = {
                "bytes": 3,
                "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            }
            with self.assertRaises(FileNotFoundError):
                weights.check(path, item)
            path.write_bytes(b"ab")
            with self.assertRaises(ValueError):
                weights.check(path, item)
            path.write_bytes(b"aaa")
            with self.assertRaises(ValueError):
                weights.check(path, item)
            path.write_bytes(b"abc")
            self.assertEqual(weights.check(path, item), path)
