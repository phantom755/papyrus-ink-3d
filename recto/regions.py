"""Plan the 13 original evaluation volumes offline. No inference or scan access.

Print JSON lines, one per job. Bounds are half-open, in the original full-resolution
Z,Y,X frame. Keep each output store separate. A scheduled crop may be empty.
"""

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BLOCK = 128


def catalogue(path=ROOT / "upstream" / "scrolls.tsv"):
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            shape = tuple(int(row["size_" + a]) for a in "zyx")
            start = int(row["reserved_z_start"])
            if min(shape) < 1 or start != 2 * shape[0] // 3:
                raise ValueError("Check original scan dimensions and reserved_z_start")
            yield row["scroll"].removeprefix("PHerc"), shape, start


def parts(start, stop, jobs):
    """Partition output blocks, retaining the precise external bounds."""
    if not 0 <= start < stop:
        raise ValueError("Check the output interval")
    first, last = start // BLOCK, (stop - 1) // BLOCK + 1
    count = last - first
    if not 1 <= jobs <= count:
        raise ValueError(f"Use between 1 and {count} jobs for this range")
    edges = [start] + [BLOCK * (first + i * count // jobs) for i in range(1, jobs)] + [stop]
    return list(zip(edges[:-1], edges[1:], strict=True))


def describe(shape, bounds, group=6):
    if group < 1 or len(shape) != 3 or len(bounds) != 3:
        raise ValueError("Use 3D bounds and a positive group size")
    blocks, source = [], []
    for limit, (start, stop) in zip(shape, bounds, strict=True):
        if not 0 <= start < stop <= limit:
            raise ValueError("Outside input extent")
        a = start // BLOCK
        b = (stop - 1) // BLOCK + 1
        blocks.append(b - a)
        source.append([max(0, (a - 1) * BLOCK), min(limit, (b + 1) * BLOCK)])
    z, y, x = blocks
    return dict(
        bounds_zyx=bounds,
        input_extent_zyx=source,
        output_blocks=z * y * x,
        output_uncompressed_bytes=z * y * x * BLOCK**3,
        distinct_crops=(z + 1) * (y + 1) * (x + 1),
        scheduled_before_empty_skip=(z + 1) * (y + math.ceil(y / group)) * (x + math.ceil(x / group)),
    )


def jobs(code, shape, start, count, group):
    z, y, x = shape
    for lo, hi in parts(start, z, count):
        plan = describe(shape, ((lo, hi), (0, y), (0, x)), group)
        plan["scroll"] = code
        plan["group"] = group
        plan["options"] = [
            "--scroll", code, "--z", f"{lo}:{hi}", "--group", str(group),
            "--output", f"ink-{code}-{lo}-{hi}.zarr",
        ]
        yield plan


def main(argv=None):
    scans = list(catalogue())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scroll", choices=[s[0] for s in scans], help="default all 13")
    parser.add_argument("--group", type=int, default=6, help="lateral group as in runner/infer.py")
    parser.add_argument("--parts", type=int, default=1, help="independent output jobs per scroll")
    args = parser.parse_args(argv)
    try:
        result = [
            job for scan in scans if args.scroll is None or args.scroll == scan[0]
            for job in jobs(*scan, args.parts, args.group)
        ]
    except ValueError as problem:
        parser.error(str(problem))
    for job in result:
        print(json.dumps(job))


if __name__ == "__main__":
    main()
