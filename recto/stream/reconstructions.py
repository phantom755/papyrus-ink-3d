"""MIT. Build the optional December 23 scan catalogue from public geometry.
This script transforms only the supplied umbilicus. No CT or ink data required.
"""
from pathlib import Path
import hashlib
from contextlib import contextmanager
from tempfile import TemporaryDirectory
import csv
import io
import json
import math
from itertools import product

import numpy as np

from _runner import HERE
from sources import catalogue, geometry

ROOT = Path(__file__).resolve().parents[1] / "upstream"
RECORD = "4d8ec37e7e41fb8c320f3ffbf9c6f0def7ce4f83c32afc935e23f30cc5f2450a"
MARGIN = 8  # Additional coverage margin only. Never use this for training selection.


def move(name, src, axis, info):
    tr = info["transform"]
    shape = tuple(info["shape"])
    volume = info["volume"]
    prefix = f"s3://vesuvius-challenge-open-data/{name}/volumes/"
    if not volume.startswith(prefix) or not volume.endswith(".vcd3d.zarr/0"):
        raise ValueError("unexpected public volume")
    old = src["volume"].removeprefix(prefix)[:14]
    new = volume.removeprefix(prefix)[:14]
    expected = f"transforms/{name}/{new}-to-{old}/transform.json"
    if tr["path"] != expected or new <= old or len(shape) != 3 or min(shape) < 256:
        raise ValueError("scan correspondence does not match")
    if not math.isclose(float(volume.removeprefix(prefix).split("-")[1][:-2]), float(src["voxel_um"])):
        raise ValueError("unexpected change of voxel spacing")

    matrix = np.array(tr["m"], np.float64)
    if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
        raise ValueError("invalid affine map")
    a, b = matrix[:, :3], matrix[:, 3]
    if not 0.95 < np.linalg.det(a) < 1.05 or a[2, 2] < .95:
        raise ValueError("unexpected scaling")
    # Source points are in zyx, the public matrices in xyz. Solve for new xyz.
    xyzn = np.linalg.solve(a, (axis[:, ::-1] - b).T).T
    moved = xyzn[:, ::-1]
    if np.max(np.abs(moved - axis)) > 120 or not (np.diff(moved[:, 0]) > 0).all():
        raise ValueError("invalid new umbilicus")
    if np.any(moved[:, 1:] < 0) or np.any(moved[:, 1:] >= np.array(shape[1:])):
        raise ValueError("umbilicus outside the image")
    if not np.allclose(xyzn @ a.T + b, axis[:, ::-1], atol=1e-7, rtol=0):
        raise ValueError("round trip failed")
    start = int(src["reserved_z_start"])
    # Solve original z = start on each vertical edge of the new box.
    first = [(start - b[2] - x * a[2, 0] - y * a[2, 1]) / a[2, 2]
             for x, y in product((0, shape[2]-1), (0, shape[1]-1))]
    lo, hi = math.floor(min(first)) - MARGIN, math.ceil(max(first)) + MARGIN
    if not 0 < lo <= hi < shape[0]:
        raise ValueError("invalid mapped start")
    row = dict(src, volume=volume, size_z=str(shape[0]), size_y=str(shape[1]),
               size_x=str(shape[2]), reserved_z_start=str(lo), reserved_z_highest=str(hi))
    return row, moved


def render(root=ROOT):
    record = HERE / "reconstructions.json"
    # A Windows checkout can change line endings.
    if hashlib.sha256(record.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != RECORD:
        raise ValueError("reconstruction metadata changed")
    doc = json.loads(record.read_bytes())
    newer = doc["scans"]
    book = catalogue(root)
    if set(book) - set(newer) != {"PHerc0800", "PHerc0826", "PHerc1545"} or len(newer) != 10:
        raise ValueError("unexpected catalogue membership")
    output, table = {}, []
    for name, orig in sorted(book.items()):
        key = f"umbilicus/umb_{name}.json"
        axis, meta = geometry(root, name, None, None)
        row = dict(orig, reserved_z_highest=orig["reserved_z_start"], original=orig["volume"])
        if name in newer:
            row, moved = move(name, row, axis, newer[name])
            note = {"source": f"Original umbilicus and {doc['source']}",
                    "original_sha256": meta["axis_sha256"],
                    "transform_blob": newer[name]["transform"]["sha"],
                    "volume": row["volume"].removesuffix("/0"),
                    "control_points": [dict(zip("zyx", [round(float(v), 2) for v in q])) for q in moved]}
            output[key] = (json.dumps(note, indent=1) + "\n").encode("utf-8")
        else:
            output[key] = (root / key).read_bytes()
        table.append(row)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(table[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    output["scrolls.tsv"] = stream.getvalue().encode("utf-8")
    return output


@contextmanager
def december():
    """Build and check the public axes in a temporary directory, without editing the checkout."""
    files = render()
    if len(files) != 14:
        raise ValueError("incomplete catalogue")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for name, data in files.items():
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)
        for name in catalogue(root):
            geometry(root, name, None, None)
        yield root


if __name__ == "__main__":
    with december() as path:
        print((path / "scrolls.tsv").read_text(encoding="utf-8"), end="")
