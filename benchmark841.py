"""Native PHerc. 0841 predictions evaluated through the published paired grids.

This program has access to geometry only to score finished predictions. It
never forwards the evaluation coordinates, normals or masks into the model.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import DOCS, PublicCT, download, predict_reader
from papyrus_ink import evaluation as ev
from papyrus_ink import exclusions, stream, weights
from papyrus_ink import reference841 as ref

BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0841/"
RAW = BASE + "volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0/"
SHAPE = (19400, 7703, 7703)
COUNTS = (30905, 18750, 10558)


def check_inputs(directory, public=False):
    records = json.loads((DOCS / "reference-0841.json").read_text())
    for item in records:
        name = item["file"]
        path = directory / name
        if not public and not path.is_file():
            raise FileNotFoundError(path)
        download(BASE + "segments/" + name, path, item["size"], item["sha256"])


def summarize(a, slab, mask):
    y = a["y"][mask]
    return {
        "radius4": ev.summarize(y, slab[mask], 4),
        "radius2": ev.summarize(y, slab[mask], 2),
        "segmented_reference": {
            name: ev.metrics(y > 127, a[name][mask]) for name in ("v3", "v4")
        },
    }


def score(read, directory, windows):
    boxes = exclusions.centers(windows, "PHerc0841")
    results = {}
    for name, expected in zip(ref.SEGMENTS, COUNTS, strict=True):
        a = ref.segment(directory, name)
        if len(a["c"]) != expected:
            raise ValueError(f"Reference count changed in {name}")
        slab, keep = ev.sample_points(
            a, read, radius=4, development=boxes, exclusion_radius=168
        )
        row = {"all": summarize(a, slab, np.ones(len(keep), bool))}
        if len(np.unique(a["y"][keep])) == 2:
            row["outside_surface_boxes"] = summarize(a, slab, keep)
        row["outside_count"] = int(keep.sum())
        results[name] = row
        print(
            name,
            "points",
            len(keep),
            "outside",
            int(keep.sum()),
            "ROC",
            row["all"]["radius4"]["max_score"]["roc_auc"],
            flush=True,
        )
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--work", required=True, type=Path, help="Fresh directory for this model"
    )
    cli.add_argument(
        "--references",
        type=Path,
        help="Directory containing the three official segment trees",
    )
    cli.add_argument(
        "--windows", type=Path, help="Path to the allowed surface training split"
    )
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Native PHerc. 0841 level-0 array")
    source.add_argument(
        "--public-ct",
        action="store_true",
        help="Read the applicable data terms before using this option",
    )
    cli.add_argument("--weights", type=Path, default=weights.DEFAULT)
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = cli.parse_args()
    root = args.work
    root.mkdir(exist_ok=True, parents=True)
    if not args.public_ct and (args.references is None or args.windows is None):
        cli.error("Offline scoring requires --references and --windows")
    refs = args.references or root / "reference"
    windows = args.windows or root / "windows.json"
    if not args.public_ct and not windows.is_file():
        raise FileNotFoundError(windows)
    download(exclusions.URL, windows, exclusions.SIZE, exclusions.DIGEST)
    check_inputs(refs, public=args.public_ct)
    raw = (
        PublicCT(root / "native", RAW, SHAPE)
        if args.public_ct
        else stream.open_source(args.source)
    )
    if tuple(raw.shape) != SHAPE:
        raise ValueError("Expected the native 9.366 um PHerc. 0841 volume")
    stream.check_spacing(9.366)
    outputs = root / "predictions"
    outputs.mkdir(exist_ok=True)
    import torch

    from papyrus_ink.crop import InkModel

    torch.manual_seed(0)
    model = InkModel(args.weights, args.device)
    results = score(predict_reader(raw, model, outputs), refs, windows)
    (root / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
