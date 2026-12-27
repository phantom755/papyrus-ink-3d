"""Check one fixed detector against separately chosen public annotations.

Use --check-only to reproduce the coordinate and crop inventories without a GPU.
This optional evaluator never writes into the model directory.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import control_data as refs
import development as dev
from sparse_surface import auc


def metrics(y, scores):
    """Keep equal-valued predictions together when calculating precision."""
    if scores.shape != (len(y), 13) or not np.isfinite(scores).all():
        raise ValueError("Expected thirteen finite scores per target")
    thin = scores[:, 4:9].max(1)
    _, indices = np.unique(thin, return_inverse=True)
    pos, neg = (np.bincount(indices[q], minlength=int(indices.max()) + 1).astype("d") for q in (y, ~y))
    flank = scores[y][:, (0, -1)]
    return dict(
        thin_ap=dev.average_precision(pos, neg),
        point_auc=auc(y, scores[:, 6]),
        thin_auc=auc(y, thin),
        wide_auc=auc(y, scores[:, 2:11].max(1)),
        relative_flanks=float(flank.mean() / max(float(thin[y].mean()), 1.0e-6)),
    )


def results(y, group, groups, scores):
    rows = []
    for j, name in enumerate(groups):
        take = group == j
        row = metrics(y[take], scores[take])
        rows.append(dict(name=name, sites=int(take.sum()), ink=int(y[take].sum()), metrics=row))
    if sum(r["sites"] for r in rows) != len(y):
        raise ValueError("Missing group")
    macro = {k: float(np.mean([a["metrics"][k] for a in rows])) for k in rows[0]["metrics"]}
    return dict(groups=rows, macro=macro, pooled=metrics(y, scores))


def prepare(t, folder, fetch):
    spec = refs.MANIFEST[t]
    axis_path = dev.HERE / ("umb_PHerc" + t + ".json")
    if dev.sha256(axis_path) != spec["axis"]:
        raise ValueError("Wrong axis")
    control, _ = dev.geometry(dev.RECTO / "upstream", None, axis_path, spec["pitch"])
    volume = json.loads(axis_path.read_text())["volume"] + "/0"
    job = refs.hand if t == "0846B" else refs.letters
    data = job(folder, axis_path, fetch)
    plan = dev.plan(data[0])
    if len(plan[1]) != spec["tiles"]:
        raise ValueError("Unexpected crop count")
    print(t, len(plan[1]), "model calls and", len(plan[2]), "CT chunks", flush=True)
    return data, plan, control, dict(scroll="PHerc" + t, volume=volume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scroll", required=True, choices=tuple(refs.MANIFEST))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--references", type=Path, help="Existing manuscript-specific label folder")
    parser.add_argument(
        "--fetch-references", action="store_true", help="Download the pinned public label files"
    )
    parser.add_argument(
        "--check-only", action="store_true", help="Check the label and crop inventories without CT"
    )
    parser.add_argument("--volume", help="Use public for the original S3 scan or pass a local Zarr path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", type=Path, default=dev.RECTO / "weights")
    args = parser.parse_args()
    if not args.check_only and not args.volume:
        parser.error("--volume is required for CT evaluation")
    if not __debug__:
        parser.error("Run with Python assertions enabled")
    t = args.scroll
    base = args.work / t
    out = base / "result.json"
    if not args.check_only and out.exists():
        raise FileExistsError(out)
    data, (units, crops, chunks), ctl, scan = prepare(
        t, args.references or base / "references", args.fetch_references
    )
    if args.check_only:
        return
    import torch
    from predictor import load

    torch.set_num_threads(2)
    model, weights = load(args.weights, torch.device(args.device))
    dev.SHAPES[t] = tuple(refs.MANIFEST[t]["shape"])
    cache = dev.load_ct(t, scan, chunks, args.volume)
    points, y, idx, names, sample, good = data
    values = dev.sample(points, units, crops, cache, ctl, model)
    del model, cache
    scores = sample(values)
    report = results(y, idx, names, scores)
    if not good.all():
        report["with_valid_normals"] = results(y[good], idx[good], names, scores[good])
    report.update(
        scroll=t,
        weights=weights,
        source=scan if args.volume == "public" else "local",
        readings=dev.digest(values),
        torch=str(torch.__version__),
        code={
            name: dev.sha256(dev.HERE / name)
            for name in (
                "controls.py",
                "control_data.py",
                "controls.json",
                "development.py",
                "sparse_surface.py",
            )
        },
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(json.dumps(report["macro"], indent=2))


if __name__ == "__main__":
    main()
