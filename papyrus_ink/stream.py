"""Deterministic overlap-and-discard tiling of a whole scan or subvolume."""

from __future__ import annotations

import itertools
import math
import time
from pathlib import Path

import numpy as np
import zarr
from numcodecs import Blosc

# These constants are independent of the input volume and requested bounds.
EDGE = 192
HALO = 32
VERSION = 3


def open_source(path, cache_mb=256):
    """Open a raw level-0 local Zarr v2 array, OME-Zarr group or ZYX .npy."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        x = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        if not path.is_dir():
            raise FileNotFoundError(path)
        store = zarr.storage.DirectoryStore(str(path))
        if cache_mb:
            store = zarr.storage.LRUStoreCache(store, max_size=cache_mb * 2**20)
        obj = zarr.open(store, mode="r")
        x = obj if isinstance(obj, zarr.Array) else obj["0"]
    if x.ndim != 3 or min(x.shape) < 1 or x.dtype != np.dtype("uint8"):
        raise ValueError("Input must be a nonempty three-dimensional uint8 ZYX scan.")
    return x


def ranges(shape, requested):
    if len(shape) != 3 or len(requested) != 3:
        raise ValueError("Expected Z, Y, X order")
    bounds = []
    for length, pair in zip(shape, requested, strict=True):
        low, high = (0, length) if pair is None else pair
        if not (0 <= low < high <= length):
            raise ValueError(
                f"Out-of-range half-open interval [{low}, {high}) for {length}"
            )
        bounds.append((int(low), int(high)))
    return tuple(bounds)


def check_spacing(voxel_um, edge=EDGE):
    if not math.isfinite(voxel_um) or voxel_um <= 0 or edge * voxel_um > 2500:
        raise ValueError("Use an isotropic scan whose cube side is at most 2.5 mm.")


def tile_grid(bounds, core):
    """A fixed lattice ensures a given voxel always gets the same context."""
    return tuple(range(low // core, (high + core - 1) // core) for low, high in bounds)


def read_tile(source, index, edge=EDGE, halo=HALO):
    core = edge - 2 * halo
    if halo < 0 or core <= 0:
        raise ValueError("The tile needs a positive interior")
    start = tuple(i * core - halo for i in index)
    src = tuple(
        slice(max(0, k), min(size, k + edge))
        for k, size in zip(start, source.shape, strict=True)
    )
    cube = np.zeros((edge,) * 3, dtype=np.uint8)
    sub = tuple(slice(s.start - k, s.stop - k) for k, s in zip(start, src, strict=True))
    cube[sub] = source[src]
    return cube


def copy_region(index, bounds, edge=EDGE, halo=HALO):
    core = edge - 2 * halo
    dest = []
    local = []
    for i, (low, high) in zip(index, bounds, strict=True):
        start = i * core
        a, b = max(start, low), min(start + core, high)
        dest.append(slice(a, b))
        local.append(slice(a - start + halo, b - start + halo))
    return tuple(dest), tuple(local)


def prepare_output(
    path,
    source_name,
    shape,
    bounds,
    voxel_um,
    resume,
    edge=EDGE,
    halo=HALO,
    shards=1,
    model_id="default",
):
    """Open an output store without destroying any pre-existing directory."""
    root = Path(path)
    core = edge - 2 * halo
    if (
        not isinstance(shards, int)
        or core < 1
        or shards < 1
        or shards > len(tile_grid(bounds, core)[0])
    ):
        raise ValueError("Use one shard per requested Z chunk at most")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("Model identifier cannot be empty")
    job = {
        "shards": shards,
        "model_id": model_id,
        "version": VERSION,
        "source": Path(source_name).resolve().as_posix(),
        "shape": list(shape),
        "bounds": [list(pair) for pair in bounds],
        "edge": edge,
        "halo": halo,
        "voxel_um": float(voxel_um),
    }
    if root.exists():
        if not resume:
            raise FileExistsError(f"{root} exists. Use --resume for the same run.")
        group = zarr.open_group(str(root), mode="r+")
        if group.attrs.get("job") != job:
            raise ValueError(
                "Refusing to mix different inputs, settings or subvolumes."
            )
        return group
    root.parent.mkdir(exist_ok=True, parents=True)
    group = zarr.open_group(str(root), mode="w-")
    group.attrs["job"] = job
    group.attrs["complete"] = False
    group.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": "ink",
            "axes": [
                {"name": ax, "type": "space", "unit": "micrometer"} for ax in "zyx"
            ],
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [float(voxel_um)] * 3}
                    ],
                }
            ],
        }
    ]
    out = group.create_dataset(
        "0",
        shape=shape,
        chunks=(core,) * 3,
        dtype="u1",
        fill_value=0,
        compressor=Blosc(cname="zstd", clevel=1, shuffle=Blosc.NOSHUFFLE),
        dimension_separator="/",
        write_empty_chunks=False,
    )
    out.attrs["quantity"] = (
        "Relative ink score. Divide by 255. Outside the requested bounds is unprocessed."
    )
    # The first chunk dimension is one. Different Z planes cannot share a
    # completion chunk. Only one writer may own a given Z plane.
    dims = tuple((s + core - 1) // core for s in shape)
    group.create_dataset(
        "done",
        shape=dims,
        chunks=tuple(min(s, d) for s, d in zip(dims, (1, 1, 64), strict=True)),
        fill_value=0,
        dtype="u1",
        compressor=None,
    )
    return group


def verify_complete(group):
    """Coordinator-only check after all shards have returned successfully."""
    job = group.attrs["job"]
    grid = tile_grid(job["bounds"], job["edge"] - 2 * job["halo"])
    cuts = tuple(slice(axis.start, axis.stop) for axis in grid)
    state = group["done"][cuts]
    missing = int(np.count_nonzero(state != 1))
    if missing:
        raise RuntimeError(f"Cannot finalize, {missing} requested tiles are incomplete")
    group.attrs["complete"] = True
    return int(state.size)


def run(source, group, model, log_every=32, shard=None):
    job = group.attrs["job"]
    bounds = job["bounds"]
    edge, halo = job["edge"], job["halo"]
    core = edge - 2 * halo
    out, done = group["0"], group["done"]
    if list(source.shape) != job["shape"] or out.shape != source.shape:
        raise ValueError("Source or output shape mismatch")
    grid = tile_grid(bounds, core)
    count = job["shards"]
    if count == 1:
        if shard is not None:
            raise ValueError("Use shard selection only for a partitioned volume")
    else:
        if not isinstance(shard, int) or not 0 <= shard < count:
            raise ValueError("Supply one valid zero-based shard index")
        grid = (grid[0][shard::count], *grid[1:])
    total = math.prod(map(len, grid))
    completed = predicted = skipped = 0
    t0 = time.monotonic()
    for index in itertools.product(*grid):
        if done[index]:
            completed += 1
            continue
        dest, local = copy_region(index, bounds, edge, halo)
        cube = read_tile(source, index, edge, halo)
        if cube.max() != cube.min():
            prediction = model(cube)
            if prediction.shape != cube.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid ink output at tile {index}")
            quant = np.rint(np.clip(prediction[local], 0, 1) * 255).astype("u1")
            if quant.any():
                out[dest] = quant
            predicted += 1
        else:
            skipped += 1
        done[index] = 1
        completed += 1
        if log_every and (
            completed == 1 or completed % log_every == 0 or completed == total
        ):
            print(
                f"Completed {completed}/{total} tiles, {predicted} evaluated, {skipped} constant, {time.monotonic() - t0:.1f}s this run",
                flush=True,
            )
    if count == 1:
        verify_complete(group)
    return {
        "total": total,
        "evaluated": predicted,
        "constant": skipped,
        "resumed": total - predicted - skipped,
    }
