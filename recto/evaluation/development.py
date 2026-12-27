"""Reproduce the two development comparisons on public labels and CT.

This optional evaluator runs separately from the inference CLI. The local
queries decide which outputs to sample only. Every model call sees one full
CT crop and one direction. No surface, labels or query indices are passed in.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RECTO = HERE.parent
sys.path[:0] = [str(RECTO / "runner"), str(RECTO.parent)]
import benchmark
import benchmark841
from papyrus_ink import evaluation, reference841
from plan import direction
from sources import Public, Local, geometry, sha256

OFFSETS = tuple(product((0, 1), repeat=3))
SIDE = 128
SHAPES = {"0841": (19400, 7703, 7703), "1447": (24297, 8343, 8343)}
EXPECTED = {
    "0841": ("8b7b76e38bc781e0153ceaec1d1b7e1460ea0f1a5a28e30e40cbc6f11877bb72",
             "32dad3a2157ea890c94efe972db3196075adf5f7ab85920d8497a9c8735756e4", 590, 1101),
    "1447": ("6a56b0e9a571328def197a1c8609471ae531620e4b54ab5332386f8fa328f5f8",
             "e39d8bc42a9e3186eff687c1c9a415c11a1b7512fde4142cea191722d4950378", 431, 954),
}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def check_labels(scroll, path, fetch):
    if scroll == "0841":
        benchmark841.check_inputs(path, public=fetch)
        return
    manifest = json.loads((benchmark.DOCS / "reference-files.json").read_text())
    for row in manifest:
        target = path / row["file"]
        if not target.exists() and not fetch:
            raise FileNotFoundError(target)
        benchmark.download(benchmark.REF + row["file"], target, row["size"], row["sha256"])


def positions(a):
    d = np.arange(-6, 7, dtype=np.float32)
    xyz = a["c"][:, None, :] + a["norm"][:, None, :] * d[:, None]
    return np.floor(xyz + .5).astype(np.int32)


def select_1447(path, name, selected):
    raw = evaluation.reference(path / name)
    keep = np.zeros((190, 66, 66), bool)
    keep[tuple(np.asarray(selected).T)] = True
    # Include a ray only when all its depths fall in the fixed reference blocks.
    valid = np.zeros(len(raw["y"]), bool)
    for i in range(0, len(valid), 80000):
        sel = slice(i, i + 80000)
        pts = positions({k: raw[k][sel] for k in ("c", "norm")})
        valid[sel] = keep[tuple(np.moveaxis(pts // SIDE, -1, 0))].all(1)
    return {k: v[valid] for k, v in raw.items()}


def prepare(scroll, path, fetch=False):
    check_labels(scroll, path, fetch)
    targets = json.loads((HERE / "blocks.json").read_text())
    shape = SHAPES[scroll]
    names = tuple(reference841.SEGMENTS if scroll == "0841" else ("w058", "w060"))
    rays, targets_ink, groups = [], [], []
    for i, name in enumerate(names):
        if scroll == "0841":
            a = reference841.segment(path, name)
        else:
            a = select_1447(path, name, targets[name])
        xyz = positions(a)
        indices = np.ravel_multi_index(np.moveaxis(xyz, -1, 0), shape)
        rays.append(indices)
        targets_ink.append(a["y"] > 127)
        groups.append(np.full(len(xyz), i, np.uint8))

    unique, inverse = np.unique(np.concatenate(rays).ravel(), return_inverse=True)
    points = np.column_stack(np.unravel_index(unique, shape)).astype("<i2")
    target = np.concatenate(targets_ink)
    if (digest(points), digest(target)) != EXPECTED[scroll][:2]:
        raise RuntimeError("Different reference sites or labels. Check the pinned inputs and environment.")
    return points, inverse.reshape(-1, 13).astype(np.int32), target, np.concatenate(groups), names


def cover(k):
    for change in OFFSETS:
        yield tuple(i + j for i, j in zip(k, change))


def plan(points):
    """Each site contributes to one block and receives eight crop estimates."""
    if points.min() < SIDE or points.max() >= 32000:
        raise ValueError("Unexpected coordinates")
    blocks = points.astype(np.int32) // SIDE
    code = blocks[:, 0] * 65536 + blocks[:, 1] * 256 + blocks[:, 2]
    order = np.argsort(code, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(code[order]) != 0, True])
    units = {}
    for lo, hi in zip(starts, starts[1:]):
        idx = order[lo:hi]
        units[tuple(map(int, blocks[idx[0]]))] = idx
    crops = sorted({tuple(i - j for i, j in zip(b, delta)) for b in units for delta in OFFSETS})
    chunks = sorted({key for crop in crops for key in cover(crop)})
    return units, crops, chunks


def axis(scroll):
    folder = RECTO / "upstream"
    path = folder / "umbilicus" / ("umb_PHerc" + scroll + ".json")
    step = 9.366 if scroll == "0841" else 8.640
    control, info = geometry(folder, None, path, step)
    original = json.loads(path.read_text())["volume"] + "/0"
    return control, dict(volume=original, scroll="PHerc" + scroll)


def load_ct(scroll, spec, chunks, volume):
    """Hold exactly the native chunks needed for one benchmark in memory."""
    if volume == "public":
        src = Public(spec, 6)
    else:
        src = Local(volume)
    try:
        if src.shape != SHAPES[scroll] or src.dtype != np.dtype("uint8"):
            raise ValueError("Wrong CT shape or dtype")

        def read_chunk(k):
            if isinstance(src, Public):
                raw = src.read("/".join(map(str, k)))
                return np.frombuffer(raw, np.uint8).reshape((SIDE,) * 3)
            return src[tuple(slice(i * SIDE, (i + 1) * SIDE) for i in k)]

        cache = {}
        with ThreadPoolExecutor(6) as pool:
            for i, (k, data) in enumerate(zip(chunks, pool.map(read_chunk, chunks)), 1):
                if data.shape != (SIDE,) * 3:
                    raise ValueError("Invalid CT chunk")
                cache[k] = data
                if i % 200 == 0:
                    print("CT chunks", i, "of", len(chunks), flush=True)
        return cache
    finally:
        src.close()


def cube(cache, k):
    patch = np.empty((2 * SIDE,) * 3, np.uint8)
    for b in cover(k):
        offset = [(i - j) * SIDE for i, j in zip(b, k)]
        patch[tuple(slice(v, v + SIDE) for v in offset)] = cache[b]
    return patch


def sample(points, units, crops, cache, control, detector):
    import torch
    num = np.zeros(len(points), np.float32)
    den = np.zeros_like(num)
    visited = np.zeros(len(points), np.uint8)
    with torch.inference_mode():
        for i, k in enumerate(crops, 1):
            patch = cube(cache, k)
            if np.count_nonzero(patch) < .05 * patch.size:
                # Match the production driver for a sparse masked edge. Count
                # its scheduled visit without adding probability or coverage.
                for q in cover(k):
                    if q in units:
                        visited[units[q]] += 1
                continue
            ink, weight = detector(patch, direction(control, k, SIDE))
            if tuple(ink.shape) != patch.shape or weight.shape != ink.shape:
                raise ValueError("Detector returned a different shape")
            # Only now look up the locations to measure in this output.
            idx = np.concatenate([units[q] for q in cover(k) if q in units])
            local = points[idx].astype(np.int32) - np.asarray(k, np.int32) * SIDE
            if local.min() < 0 or local.max() >= 2 * SIDE:
                raise ValueError("Coordinate outside crop")
            at = tuple(torch.as_tensor(local.T.copy(), device=ink.device, dtype=torch.long))
            a, b = torch.stack((ink[at], weight[at])).cpu().numpy()
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ArithmeticError("Nonfinite model output")
            distance = ((local.astype(np.float32) - 127.5) / 48.) ** 2
            w = np.maximum(.001, np.exp(-.5 * distance.sum(1)))
            num[idx] += a * w
            den[idx] += b * w
            visited[idx] += 1
            del patch, ink, weight, a, b
            if i % 30 == 0 or i == len(crops):
                print("Crops", i, "of", len(crops), flush=True)
    if (visited != 8).any():
        raise RuntimeError("Incomplete overlap")
    return np.clip(np.rint(255 * (num / np.maximum(.001, den))), 0, 255).astype(np.uint8)


def histogram(a):
    return np.bincount(a, minlength=256).astype(np.float64)


def average_precision(positive, negative):
    n = positive[::-1]
    tp = n.cumsum()
    total = tp + negative[::-1].cumsum()
    return float((n * tp / np.maximum(total, 1.)).sum() / n.sum())


def evaluate(scroll, readings, rays, target, region, names):
    """Equal region weight. Collapse ties at each complete score threshold."""
    x = readings[rays]
    center = x[:, 4:9].max(1)
    good = np.ones(len(x), bool)
    if scroll == "0841":
        # The older comparison lacks only the +6 voxel at this background site.
        good[16664] = False
    rows = {}
    for i, name in enumerate(names):
        take = region == i
        ink, blank = take & target, take & ~target
        thin = average_precision(histogram(center[ink]), histogram(center[blank]))
        positive = ink & good
        negative = blank & good
        side = x[positive][:, (0, -1)]
        c = histogram(center[positive])
        b = histogram(center[negative]) * (positive.sum() / negative.sum())
        j = average_precision(c, b + histogram(side.max(1)))
        rows[name] = {
            "n": int(take.sum()), "positive": int(ink.sum()), "thin_ap": thin,
            "joint_ap": j, "relative_flanks": float(side.mean() / max(center[positive].mean(), 1e-9)),
        }
    macro = {k: float(np.mean([v[k] for v in rows.values()]))
             for k in ("thin_ap", "joint_ap", "relative_flanks")}
    return dict(macro=macro, regions=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scroll", required=True, choices=SHAPES)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--references", type=Path, help="Existing local label directory")
    cli.add_argument("--fetch-references", action="store_true", help="Download pinned reference files")
    cli.add_argument("--volume", help="Local CT Zarr group, level zero, or public for S3")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--weights", type=Path, default=RECTO / "weights")
    cli.add_argument("--check-only", action="store_true", help="Validate labels and sampling without CT")
    args = cli.parse_args()
    if not args.check_only and not args.volume:
        cli.error("--volume is required for CT evaluation")
    t = args.scroll
    base = args.work / t
    refs = args.references or base / "references"
    points, rays, target, region, names = prepare(t, refs, args.fetch_references)
    units, crops, chunks = plan(points)
    if (len(crops), len(chunks)) != EXPECTED[t][2:]:
        raise RuntimeError("Reference crop selection mismatch")
    print("Ready", t, len(rays), "rays", len(points), "voxels", len(crops), "crops", flush=True)
    if args.check_only:
        return
    import torch
    from predictor import load
    torch.set_num_threads(2)
    model, weights = load(args.weights, torch.device(args.device))
    control, spec = axis(t)
    cache = load_ct(t, spec, chunks, args.volume)
    values = sample(points, units, crops, cache, control, model)
    report = evaluate(t, values, rays, target, region, names)
    report.update(scroll=t, weights=weights, source=spec if args.volume == "public" else "local",
                  program=sha256(Path(__file__)), readings=digest(values), torch=str(torch.__version__))
    out = base / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report["macro"], indent=2), flush=True)


if __name__ == "__main__":
    main()
