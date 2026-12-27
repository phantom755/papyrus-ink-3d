"""Optional trilinear surface comparison on the 60,213 PHerc. 841 sites.

Generate labels on this machine. Query only finished Gaussian-blended outputs.
DeepakEz's benchmark in ScrollPrize/villa PR 2877 provides the protocol.
For the reference implementation of these statistics see the citations in
sparse_surface.py. These development data are shared with the nearest-site test.
"""
from pathlib import Path
import argparse
import json
import numpy as np

import development as dev
import sparse_surface as tri


def addresses(path, fetch=False):
    old, rays, target, groups, names = dev.prepare("0841", path, fetch)
    sites = [dev.reference841.segment(path, name) for name in names]
    pos, norm = (np.concatenate([s[k] for s in sites]) for k in ("c", "norm"))
    if len(pos) != 60213:
        raise ValueError("Wrong benchmark site count")
    corners, inv, coeff = tri.query(pos, norm)
    # Request nearest-site measurements in the same run as a reproduction check.
    union, index = np.unique(np.vstack((old, corners)), axis=0, return_inverse=True)
    index = index.ravel()
    old_index = index[:len(old)]
    tri_index = index[len(old):][inv]
    if union.min() < 0 or np.any(union.max(0) >= dev.SHAPES["0841"]):
        raise ValueError("Sample outside the CT volume")
    return (union.astype("<i2"), old_index, tri_index, coeff, rays, target, groups, names)


def score(data, values):
    points, old, ix, coef, rays, target, groups, names = data
    if values.dtype != np.uint8 or values.shape != (len(points),):
        raise ValueError("Expected native uint8 samples")
    z = tri.sample(values, ix, coef)
    result = tri.evaluate(target, z, groups)
    for row, name in zip(result["by_region"], names):
        row["name"] = name
    result["nearest"] = dev.evaluate("0841", values[old], rays, target, groups, names)
    result["voxel_list"] = dev.digest(points)
    result["readings"] = dev.digest(values)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--references", type=Path)
    p.add_argument("--fetch-references", action="store_true")
    p.add_argument("--volume", help="Path of original PHerc. 841 CT or public")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if not args.check_only and not args.volume:
        p.error("Provide --volume or use --check-only")
    tri.test()
    data = addresses(args.references or args.work / "0841/references", args.fetch_references)
    points = data[0]
    units, crops, chunks = dev.plan(points)
    print("Queries", len(points), "Crops", len(crops), "Chunks", len(chunks), dev.digest(points))
    if args.check_only:
        return
    from predictor import load
    import torch
    torch.set_num_threads(2)
    model, weights = load(dev.RECTO / "weights", torch.device("cuda"))
    control, spec = dev.axis("0841")
    cache = dev.load_ct("0841", spec, chunks, args.volume)
    values = dev.sample(points, units, crops, cache, control, model)
    report = score(data, values)
    report.update(weights=weights, torch=str(torch.__version__))
    out = args.work / "0841/surface.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(report["mean_of_regions"])


if __name__ == "__main__":
    main()
