"""Offline tests of the optional benchmark, without CT, weights or reference images."""
import numpy as np
import torch
from development import SIDE, plan, axis, sample, histogram, average_precision


def test_sampling():
    torch.set_num_threads(1)
    p = np.array([[295, 317, 341], [375, 373, 383], [384, 297, 326]], np.int16)
    units, crops, chunks = plan(p)
    assert len(units) == 2 and len(crops) == 12 and len(chunks) == 36
    # A constant value per native chunk checks both the in-crop indices and overlap.
    cache = {key: np.full((SIDE,) * 3, i + 1, np.uint8) for i, key in enumerate(chunks)}
    reference = np.array([cache[tuple(pos // SIDE)][0, 0, 0] for pos in p])
    controls, _ = axis("0841")

    def detector(raw, direction):
        assert raw.dtype == np.uint8 and raw.shape == (256, 256, 256)
        assert np.isclose(np.linalg.norm(direction), 1.)
        value = torch.from_numpy(raw).float().div_(255.)
        return value, torch.ones(1).expand_as(value)

    out = sample(p, units, crops, cache, controls, detector)
    np.testing.assert_array_equal(out, reference)

    def no_signal(patch, direction):
        raise AssertionError("Empty crop must not be evaluated")

    blank = np.zeros((SIDE,) * 3, np.uint8)
    sparse = sample(p, units, crops, {k: blank for k in chunks}, controls, no_signal)
    np.testing.assert_array_equal(sparse, np.zeros(len(p), np.uint8))


def test_scoring():
    a, b = histogram([10, 11]), histogram([2, 2, 3])
    assert average_precision(a, b) == 1.
    assert average_precision(a, a) == .5
    # All tied at the only threshold.
    assert average_precision(2. * a, 3. * a) == .4


if __name__ == "__main__":
    test_scoring()
    test_sampling()
    print("Development scoring and voxel sampling tests passed")
