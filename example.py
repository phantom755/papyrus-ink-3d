"""Exercise the whole CLI using just one authentic PHerc. 0841 input cube.

Only the requested core is meaningful. This example is an installation and
reproducibility check, not a benchmark of reading quality.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import zarr

import benchmark
import benchmark841
from papyrus_ink import stream, weights

ROOT = Path(__file__).resolve().parent
CENTER = (14656, 4032, 3520)
INPUT_SHA256 = "4e761ce32a02a3f897da4e2ad5ffd18b0078d3e6943d901727f25adba7312b48"
SCORE_SHA256 = "23bfe557162a6a7320f0a1fe5d2905f5fba291573955e91d4e9b5cf08fa4274c"
SHAPE = (384,) * 3
BOX = (slice(128, 256),) * 3


def digest(a):
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def prepare(folder, source):
    if tuple(source.shape) != benchmark841.SHAPE:
        raise ValueError("Expected native PHerc. 0841")
    ix = tuple(i // 128 for i in CENTER)
    raw = stream.read_tile(source, ix)
    if digest(raw) != INPUT_SHA256:
        raise ValueError("Different CT data. Check scan, level, orientation and cache.")
    path = folder / "raw.npy"
    # Preserve the lattice phase by translating along each axis by a multiple
    # of 128. Outside the central input there's no data to be evaluated.
    array = np.zeros(SHAPE, "u1")
    array[(slice(96, 288),) * 3] = raw
    with path.open("xb") as f:
        np.save(f, array, allow_pickle=False)
    return path


def verify(folder, exact=False):
    source = stream.open_source(folder / "raw.npy")
    if (
        source.shape != SHAPE
        or digest(stream.read_tile(source, (1, 1, 1))) != INPUT_SHA256
    ):
        raise ValueError("Missing or altered input example")
    group = zarr.open_group(str(folder / "out.zarr"), mode="r")
    job = group.attrs["job"]
    markers = group["done"][:]
    if not (
        group.attrs["complete"]
        and job["bounds"] == [[128, 256]] * 3
        and markers.shape == (3, 3, 3)
        and markers[1, 1, 1] == 1
        and markers.sum() == 1
    ):
        raise ValueError("Wrong or unfinished evaluation range")
    if group["0"].shape != SHAPE or group["0"].dtype != np.uint8:
        raise ValueError("Unexpected result array")
    result = group["0"][:]
    scores = result[BOX]
    if not scores.any() or scores.max() == scores.min() or result.sum() != scores.sum():
        raise ValueError("Missing predictions or output beyond requested range")
    fingerprint = digest(scores)
    if exact and fingerprint != SCORE_SHA256:
        raise ValueError("Score bytes differ from the recorded ROCm run")
    return {
        "native_center_zyx": CENTER,
        "input_sha256": INPUT_SHA256,
        "score_sha256": fingerprint,
        "matches_recorded_bytes": fingerprint == SCORE_SHA256,
        "voxels": scores.size,
        "nonzero": int(np.count_nonzero(scores)),
        "at_least_128": int(np.count_nonzero(scores >= 128)),
        "maximum": int(scores.max()),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--work",
        type=Path,
        required=True,
        help="Use a new directory for a fresh example",
    )
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--public-ct",
        action="store_true",
        help="Obtain the 27 chunks from the official host after reviewing the data terms",
    )
    src.add_argument("--source", type=Path, help="Full local PHerc. 0841 scan")
    src.add_argument(
        "--verify-only", action="store_true", help="Check an existing example offline"
    )
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--weights", type=Path, default=weights.DEFAULT)
    cli.add_argument(
        "--exact",
        action="store_true",
        help="Also require the recorded ROCm output digest",
    )
    args = cli.parse_args()
    folder = args.work.resolve()
    if not args.verify_only:
        folder.mkdir(exist_ok=True, parents=True)
        if any((folder / f).exists() for f in ("raw.npy", "out.zarr")):
            cli.error("Use a new directory, or --verify-only for an existing result")
        raw = (
            benchmark.PublicCT(folder / "native", benchmark841.RAW, benchmark841.SHAPE)
            if args.public_ct
            else stream.open_source(args.source)
        )
        src = prepare(folder, raw)
        cmd = [
            sys.executable,
            "-m",
            "papyrus_ink",
            str(src),
            str(folder / "out.zarr"),
            "--voxel-um",
            "9.366",
            "--device",
            args.device,
            "--weights",
            str(args.weights.resolve()),
        ]
        for axis in "zyx":
            cmd.extend(["--" + axis, "128", "256"])
        subprocess.run(cmd, cwd=ROOT, check=True)
    print(json.dumps(verify(folder, args.exact), indent=2))


if __name__ == "__main__":
    main()
