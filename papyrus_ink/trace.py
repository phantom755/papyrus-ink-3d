"""Connect peaks of the crop-local surface estimate without folding onto a ray.

Build the dependency-free Rust kernels explicitly with python -m papyrus_ink.trace.
"""

import ctypes as ct
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

from . import geometry

SUFFIX = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
NATIVE = Path(__file__).resolve().parent / "native" / ("trackband" + SUFFIX)


def build():
    src = Path(__file__).with_name("trackband.rs").resolve()
    NATIVE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rustc",
            "--edition",
            "2021",
            "--crate-type",
            "cdylib",
            "-O",
            str(src),
            "-o",
            str(NATIVE),
        ],
        check=True,
    )


@lru_cache(maxsize=1)
def kernel():
    if not NATIVE.is_file():
        raise FileNotFoundError(
            "Build the sheet tracer with python -m papyrus_ink.trace"
        )
    func = ct.CDLL(str(NATIVE)).trace_band
    func.argtypes = [
        ndpointer(np.uint8, 3, flags=("C_CONTIGUOUS", "ALIGNED")),
        ndpointer(np.int32, 3, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")),
        ct.c_size_t,
        ct.c_int,
        ct.c_ubyte,
        ct.c_int,
        ct.c_size_t,
        ct.c_int,
        ct.c_int,
    ]
    func.restype = ct.c_int
    return func


def direction(a, step=3):
    """Leading gradient axis and expected depth change along each other axis."""
    differences = []
    for axis in range(3):
        plus = [slice(1, -1, step)] * 3
        minus = plus.copy()
        plus[axis] = slice(2, len(a), step)
        minus[axis] = slice(0, len(a) - 2, step)
        difference = a[tuple(plus)].astype("f") - a[tuple(minus)].astype("f")
        differences.append(difference.ravel())
    g = np.stack(differences)
    _, frame = np.linalg.eigh(g @ g.T)
    normal = frame[:, -1]
    axis = int(np.argmax(abs(normal)))
    shear = np.rint(-np.delete(normal, axis) * 16 / normal[axis]).astype(int)
    return axis, tuple(map(int, shear))


def owners(probability, min_size=152):
    """Estimate the dominant direction, then label disjoint thin peaks."""
    p = np.asarray(probability)
    if p.ndim != 3 or len(set(p.shape)) != 1 or not 16 <= len(p) <= 256:
        raise ValueError(
            "Expected a single cubic surface response with edge 16 through 256"
        )
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Surface responses must be finite and in [0, 1]")
    if not 1 <= min_size <= p.size:
        raise ValueError("Invalid minimum component size")
    axis, slope = direction(p)
    q = (p * 255 + 0.5).astype(np.uint8)
    src = np.ascontiguousarray(np.moveaxis(q, axis, -1))
    out = np.empty_like(src, dtype=np.int32)
    count = kernel()(src, out, len(src), 115, 56, min_size, 29, *slope)
    if count < 0:
        raise RuntimeError(f"Surface tracer failed with status {count}")
    return np.ascontiguousarray(np.moveaxis(out, -1, axis))


def sheets(ct, probability, inner=128):
    if ct.shape != probability.shape:
        raise ValueError("Crop and response must occupy the same lattice")
    labels = owners(probability)
    return geometry.orient(geometry.components(ct, probability, labels, inner=inner))


if __name__ == "__main__":
    build()
    print("Built", NATIVE)
