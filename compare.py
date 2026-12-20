"""Compare both isolated pathways, their simple average and the released fusion.

This optional program measures finished crop predictions. No evaluation input
or annotation is passed to the networks. Its cache can be much larger than the
ordinary accuracy benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import benchmark as b
import benchmark841 as b841
from papyrus_ink import evaluation as ev
from papyrus_ink import exclusions, fusion, reference841, stream, weights

METHODS = ("primary", "secondary", "simple", "fused")


def variants(a, b, distance):
    """A simple comparator averages co-supported scores and passes single hits through."""
    common = (a > 0) & (b > 0)
    average = np.maximum(a, b)
    average[common] = np.rint((a[common].astype("f") + b[common]) * 0.5).astype("u1")
    return np.stack([a, b, average, fusion.combine(a, b, distance)], axis=-1)


def read_predictions(raw, model, directory):
    """Compute and save all arms with a single model pass per core."""
    directory.mkdir(parents=True, exist_ok=True)
    count = 0

    def read(index):
        nonlocal count
        name = "_".join(map(str, index))
        path = directory / (name + ".npz")
        if path.is_file():
            with np.load(path, allow_pickle=False) as handle:
                return handle["scores"]
        ct = stream.read_tile(raw, index)
        if ct.max() == ct.min():
            size = stream.EDGE - 2 * stream.HALO
            scores = np.zeros((size, size, size, len(METHODS)), "u1")
        else:
            scores = variants(*model.branches(ct))
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, scores=scores)
        tmp.replace(path)
        count += 1
        if count == 1 or count % 25 == 0:
            print("Computed", count, "new cores", flush=True)
        return scores

    return read


def width(slab):
    """How often do near-peak values span at least four nominal sample intervals?"""
    peak = slab.max(1)
    n = len(slab) // 10
    selected = np.argsort(-peak.astype("f"), kind="stable")[:n]
    selected = selected[peak[selected] > 0]
    if not len(selected):
        return {"n": 0, "fraction_broad": None, "mean_samples": None, "cutoff": None}
    values = slab[selected].astype("f")
    near = values >= values.max(1, keepdims=True) * np.float32(0.8)
    span = near.shape[1] - 1 - np.argmax(near[:, ::-1], 1) - np.argmax(near, 1)
    return {
        "n": len(selected),
        "fraction_broad": float((span >= 4).mean()),
        "mean_samples": float(near.sum(1).mean()),
        "cutoff": int(peak[selected].min()),
    }


def matched_depth(slabs, rows):
    """Compare the same marked, commonly supported points in each pathway."""
    x = slabs[rows].astype("f")
    if not len(x):
        return {
            "n": 0,
            "fraction_broad": None,
            "mean_abs_peak_offset": None,
            "central_mass": None,
        }
    offset = np.abs(np.arange(x.shape[1]) - x.shape[1] // 2)
    maximum = x.max(1, keepdims=True)
    if (maximum <= 0).any():
        raise ValueError("Matched positions need support")
    hits = x == maximum
    error = (hits * offset).sum(1) / hits.sum(1)
    mass = x[:, offset <= 2].sum(1) / x.sum(1)
    near = x >= maximum * np.float32(0.8)
    span = near.shape[1] - 1 - np.argmax(near[:, ::-1], 1) - np.argmax(near, 1)
    return {
        "n": len(x),
        "fraction_broad": float((span >= 4).mean()),
        "mean_abs_peak_offset": float(error.mean()),
        "central_mass": float(mass.astype("d").mean()),
    }


def measure(y, slabs, radius):
    middle = slabs.shape[1] // 2
    if radius > middle or radius < 2 or slabs.shape[-1] != len(METHODS):
        raise ValueError("Incompatible slab")
    joint = (y > 127) & (
        slabs[:, middle - radius : middle + radius + 1].max(1) > 0
    ).all(1)
    report = {}
    for i, name in enumerate(METHODS):
        x = slabs[:, middle - radius : middle + radius + 1, i]
        report[name] = ev.summarize(y, x, radius)
        report[name]["top_decile"] = width(x)
        report[name]["matched_ink"] = matched_depth(x, joint)
        report[name]["radius2_max"] = ev.metrics(
            y > 127, x[:, radius - 2 : radius + 3].max(1)
        )
    return report


def regions(code, folder):
    if code == "0841":
        for key, n in zip(reference841.SEGMENTS, b841.COUNTS, strict=True):
            a = reference841.segment(folder, key)
            if len(a["c"]) != n:
                raise ValueError(f"Unexpected sample count for {key}")
            yield key, a
    elif code == "1447":
        for name in ("w058", "w060"):
            yield name, ev.reference(folder / name)
    else:
        raise ValueError("Unexpected scroll")


def compare(code, folder, windows, reader, gallery=None):
    from papyrus_ink import review

    views = []
    filters = [(exclusions.centers(windows, "PHerc" + code), 168)]
    if code == "1447":
        filters.append(
            (np.loadtxt(b.DOCS / "development-centres.txt", dtype=int, ndmin=2), 224)
        )
    radius = 4 if code == "0841" else 5
    sample_radius = 4 if code == "0841" else 6
    result = {
        "scroll": code,
        "score_radius": radius,
        "exclusion_radius_samples": sample_radius,
        "regions": {},
    }
    for name, a in regions(code, folder):
        slabs, kept = ev.sample_regions(
            a, reader, filters, radius=sample_radius, channels=len(METHODS)
        )
        subsets = {"all": np.ones(len(slabs), bool), "outside_surface_boxes": kept[0]}
        if code == "1447":
            subsets["spatially_separate"] = kept[1]
            subsets["outside_both"] = kept[0] & kept[1]
        row = {}
        for label, ok in subsets.items():
            truth = a["y"][ok]
            if np.unique(truth > 127).size < 2:
                row[label] = {
                    "points": int(ok.sum()),
                    "reason": "Both classes required",
                }
                continue
            row[label] = measure(truth, slabs[ok], radius)
            if code == "0841":
                row[label]["segmented_reference"] = {
                    key: ev.metrics(truth > 127, a[key][ok]) for key in ("v3", "v4")
                }
            print(
                name,
                label,
                len(truth),
                [round(row[label][k]["max_score"]["roc_auc"], 5) for k in METHODS],
                flush=True,
            )
        if gallery is not None:
            views.extend(review.panels(code, name, a, slabs, radius))
        result["regions"][name] = row
        del slabs
    if gallery is not None:
        review.write(gallery, code, views)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scroll", choices=("0841", "1447"), required=True)
    cli.add_argument(
        "--work",
        type=Path,
        required=True,
        help="Use a fresh directory per code or weight revision",
    )
    cli.add_argument("--weights", type=Path, default=weights.DEFAULT)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Local native level-0 scan")
    source.add_argument(
        "--public-ct",
        action="store_true",
        help="After reviewing the applicable scan data terms",
    )
    cli.add_argument(
        "--references",
        type=Path,
        help="Local annotation root as for the corresponding benchmark",
    )
    cli.add_argument(
        "--gallery",
        type=Path,
        help="Save a new private offline HTML view of all scored locations",
    )
    args = cli.parse_args()
    if args.gallery is not None and args.gallery.exists():
        cli.error("Choose an unused --gallery path")
    base = args.work / args.scroll
    refs = args.references or base / "references"
    if not args.public_ct and args.references is None:
        cli.error("Provide --references for a local CT run")
    module = b841 if args.scroll == "0841" else b
    if args.scroll == "0841":
        b841.check_inputs(refs, public=args.public_ct)
    else:
        for item in json.loads((b.DOCS / "reference-files.json").read_text()):
            name = item["file"]
            dest = refs / name
            if not dest.is_file() and not args.public_ct:
                raise FileNotFoundError(dest)
            b.download(b.REF + name, dest, item["size"], item["sha256"])
    windows = args.weights / "mini" / "windows.json"
    if not windows.is_file():
        cli.error("Run assemble.py first")
    b.download(exclusions.URL, windows, exclusions.SIZE, exclusions.DIGEST)
    raw = (
        b.PublicCT(base / "native", module.RAW, module.SHAPE)
        if args.public_ct
        else stream.open_source(args.source)
    )
    if tuple(raw.shape) != module.SHAPE:
        raise ValueError("Unexpected native volume dimensions")
    stream.check_spacing(9.366 if args.scroll == "0841" else 8.64)
    import torch

    from papyrus_ink.crop import InkModel

    torch.manual_seed(0)
    model = InkModel(args.weights, args.device)
    reader = read_predictions(raw, model, base / "comparison")
    out = compare(args.scroll, refs, windows, reader, args.gallery)
    (base / "comparison.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
