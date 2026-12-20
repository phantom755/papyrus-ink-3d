"""Combine two voxel-aligned, independently traced response fields."""

import numpy as np
from scipy.ndimage import maximum_filter


def fuse_values(primary, alternate, distance, near_primary):
    """Fuse 8-bit responses. Distance is a nonnegative residual in 1/64 voxel.

    A nonzero score denotes assigned support. The secondary trace has full
    reliability through one voxel and tapers to zero at three. Where both
    traces support the same voxel, blend toward their average in proportion
    to that reliability. Keep a weaker fallback for isolated alternate support.
    """
    x = primary.astype(np.float32)
    y = alternate.astype(np.float32)
    t = np.clip((192 - distance.astype(np.float32)) / 128, 0, 1)
    shared = (primary > 0) & (alternate > 0)
    fallback = np.rint(y * (0.5 + 0.5 * t))
    # When the primary already occupies the immediate neighborhood, damp
    # adjacent fallback predictions to reduce duplicate strong bands.
    fallback[near_primary] *= np.float32(0.66)
    r = np.where(primary > 0, x, fallback)
    r[shared] = x[shared] + (y[shared] - x[shared]) * (0.5 * t[shared])
    return np.rint(r).astype(np.uint8)


def combine(primary, alternate, distance):
    """Return core-only predictions. No neighborhood crosses a core boundary."""
    if any(
        a.dtype != np.uint8 or a.ndim != 3 or a.shape != primary.shape
        for a in (primary, alternate, distance)
    ):
        raise ValueError("Expected three aligned uint8 cubes")
    neighborhood = maximum_filter(primary > 0, size=5, mode="constant", cval=False)
    return fuse_values(primary, alternate, distance, neighborhood)
