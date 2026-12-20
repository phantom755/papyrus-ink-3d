"""Independent implementation of the six PHerc. 0841 evaluation windows.

Evaluation alone. The sampling convention follows DeepakEz's proposal on
ScrollPrize/villa PR 2877, including the registration convention of C. Thomas
and S. Chicoineau. The input manifest pins both scan grids, annotation masks
and published reader renders. None of this module enters the ink predictor.
"""

import json
from pathlib import Path

import numpy as np
import tifffile
from numcodecs import blosc
from scipy.ndimage import map_coordinates

SEGMENTS = {
    "20260220213127-w00": [(312, 624), (416, 624), (520, 520)],
    "20260220214732-auto_grown_20260220144552896": [(520, 312), (156, 416)],
    "20260221022814-auto_grown_20260220174252405": [(208, 468)],
}

FINE = "20260319124803-2.403um"
COARSE = "20250821151531-9.366um"
LABELS = "ink-labels/2.403um-volume-20260319124803/20260918"


def mesh(root, scan):
    path = root / "mesh" / f"{root.name[:14]}-on-{scan}.tifxyz"
    grid = np.stack(
        [tifffile.imread(path / f"{k}.tif") for k in "zyx"], axis=-1
    ).astype(np.float64)
    grid[(grid < 0).any(-1)] = np.nan
    scale = np.array(json.loads((path / "meta.json").read_text())["scale"])
    if not np.allclose(scale, 0.05):
        raise ValueError("Unexpected mesh scale")
    return grid


def annotation(path, points):
    """Read only requested 512x512 chunks in a checksum-pinned Zarr v3 shard.

    Applies only to the nine arrays in the accompanying reference manifest.
    Missing chunks within the shard have a defined fill value of zero.
    The caller verifies SHA-256 for each full file before using it.
    """
    spec = json.loads((path / "zarr.json").read_text())
    shape = np.array(spec["shape"])
    outer = np.array(spec["chunk_grid"]["configuration"]["chunk_shape"])
    codec = spec["codecs"][0]
    config = codec["configuration"]
    if (
        spec["data_type"] != "uint8"
        or spec["fill_value"] != 0
        or codec["name"] != "sharding_indexed"
        or config["chunk_shape"] != [512, 512]
        or config["index_location"] != "end"
        or [item["name"] for item in config["index_codecs"]] != ["bytes", "crc32c"]
        or [item["name"] for item in config["codecs"]] != ["bytes", "blosc"]
        or (outer != (shape + 511) // 512 * 512).any()
    ):
        raise ValueError("Unsupported validation mask layout")
    shard = (path / "c/0/0").read_bytes()
    count = int(np.prod(outer // 512))
    table_start = len(shard) - 4 - 16 * count
    index = np.frombuffer(shard, "<u8", offset=table_start, count=2 * count)
    index = index.reshape(count, 2)
    if (points < 0).any() or (points >= shape).any():
        raise IndexError("Label pixel out of bounds")
    keys = np.ravel_multi_index((points // 512).T, outer // 512)
    order = keys.argsort(kind="stable")
    out = np.zeros(len(points), dtype=bool)
    if not len(out):
        return out
    for group in np.split(order, 1 + np.flatnonzero(np.diff(keys[order]))):
        start, length = map(int, index[keys[group[0]]])
        if start == length == 2**64 - 1:
            continue
        if length < 1 or start + length > table_start:
            raise ValueError("Invalid reference chunk")
        decoded = blosc.decompress(shard[start : start + length])
        chunk = np.frombuffer(decoded, np.uint8).reshape(512, 512)
        out[group] = chunk[tuple((points[group] % 512).T)] > 0
    return out


def sample(data, coords):
    return map_coordinates(
        data, coords.T, order=1, mode="constant", cval=np.nan, output=np.float64
    )


def segment(directory, name, full=False):
    root = Path(directory) / name
    a, b = mesh(root, FINE), mesh(root, COARSE)
    n, m = np.array(a.shape[:2]), np.array(b.shape[:2])
    work = np.full(tuple(n), full, dtype=bool)
    for y, x in SEGMENTS[name]:
        work[y : y + 104, x : x + 104] = True
    work &= np.isfinite(a).all(-1)
    rc = np.argwhere(work)
    folder = root / LABELS

    def mask(key):
        return annotation(folder / f"{key}.zarr/0", rc * 20)

    keep = mask("supervision") & mask("validation")
    rc = rc[keep]
    truth = mask("inklabels")
    # Align the centers of the cells in the two representations. The canvas
    # dimensions are exactly twenty times the respective grid dimensions.
    ratio = m / n
    uv = (rc + 0.5) * ratio - 0.5

    def locate(dy, dx):
        p = uv + np.array([dy, dx]) * ratio
        return np.stack([sample(axis, p) for axis in b.transpose(2, 0, 1)], axis=-1)

    ct = locate(0, 0)
    # Cross product in ZYX order. Both signs enter each symmetric slab.
    du = locate(1, 0) - locate(-1, 0)
    dv = locate(0, 1) - locate(0, -1)
    normal = np.cross(du, dv)
    with np.errstate(invalid="ignore", divide="ignore"):
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    valid = np.isfinite(ct).all(1) & np.isfinite(normal).all(1)
    rows = {"rc": rc, "y": truth.astype("u1") * 255, "c": ct, "norm": normal}
    for reader in ("v3", "v4"):
        (f,) = (root / "ink-detection").glob(f"*reader-{reader}-*.tif")
        data = tifffile.imread(f)
        if tuple(data.shape) != tuple(20 * m):
            raise ValueError("Unexpected render canvas")
        rows[reader] = sample(data, uv * 20.0 - 0.5)
        if not np.isfinite(rows[reader][valid]).all():
            raise ValueError("Missing reference scores")
    return {k: v[valid] for k, v in rows.items()}
