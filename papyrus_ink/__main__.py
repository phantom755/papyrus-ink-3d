"""Produce a level-0 3D ink volume from a local raw CT scan."""

import argparse
from pathlib import Path

from . import stream, weights


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "source",
        type=Path,
        help="Input OME-Zarr v2 root, level-0 Zarr array, or uint8 ZYX .npy",
    )
    cli.add_argument("output", type=Path, help="New local Zarr v2 output directory")
    cli.add_argument(
        "--voxel-um",
        type=float,
        required=True,
        help="Physical size in micrometers of one isotropic native voxel",
    )
    for key in "zyx":
        cli.add_argument(
            "--" + key,
            nargs=2,
            metavar=("START", "STOP"),
            type=int,
            help=f"Optional half-open native {key} interval",
        )
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    cli.add_argument("--weights", type=Path, default=weights.DEFAULT)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument(
        "--shards",
        type=int,
        default=1,
        help="Partition the requested Z chunks among this many workers",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--initialize",
        action="store_true",
        help="Create an output store for a parallel job, without predicting",
    )
    mode.add_argument(
        "--shard", type=int, help="Process or resume one zero-based partition"
    )
    mode.add_argument(
        "--finalize",
        action="store_true",
        help="Check every requested completion marker and mark the job complete",
    )
    cli.add_argument("--cache-mb", type=int, default=256)
    cli.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Charts from the same raw cube per GPU batch",
    )
    return cli


def main():
    args = parser().parse_args()
    stream.check_spacing(args.voxel_um)
    if args.cache_mb < 0:
        raise ValueError("A negative cache capacity is invalid")
    if args.output.resolve().is_relative_to(args.source.resolve()):
        raise ValueError("Output must be separate from the source")
    source = stream.open_source(args.source, args.cache_mb)
    bounds = stream.ranges(source.shape, (args.z, args.y, args.x))
    print(
        "Input ZYX",
        source.shape,
        "Bounds",
        bounds,
        "Cube edge",
        stream.EDGE,
        flush=True,
    )
    parallel = args.shards > 1
    partitioned = args.initialize or args.shard is not None or args.finalize
    if args.shards < 1 or parallel != partitioned:
        raise ValueError(
            "With --shards N above 1 choose --initialize, --shard I or --finalize"
        )
    if args.shards > len(stream.tile_grid(bounds, stream.EDGE - 2 * stream.HALO)[0]):
        raise ValueError("Too many shards for this Z range")
    if args.shard is not None and not 0 <= args.shard < args.shards:
        raise ValueError("Shard index must lie in [0, N)")
    if parallel and args.resume:
        raise ValueError("A selected shard resumes automatically")
    if args.batch < 1:
        raise ValueError("Batch size must be positive")
    if args.output.exists() and not (args.resume or (parallel and not args.initialize)):
        raise FileExistsError("Output exists. Use --resume only for the same job.")
    if parallel and not args.initialize and not args.output.exists():
        raise FileNotFoundError("Run --initialize once before a parallel job")

    def store():
        return stream.prepare_output(
            args.output,
            args.source,
            source.shape,
            bounds,
            args.voxel_um,
            args.resume or (parallel and not args.initialize),
            shards=args.shards,
            model_id=f"papyrus-v3-{args.device}-b{args.batch}",
        )

    if args.initialize:
        store()
        print("Initialized", args.shards, "partitions", flush=True)
        return
    if args.finalize:
        print("Complete", stream.verify_complete(store()), "tiles", flush=True)
        return
    import torch

    from .crop import InkModel

    torch.manual_seed(0)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch cannot see a GPU. The slower CPU implementation is available with --device cpu."
        )
    model = InkModel(args.weights, args.device, args.batch)
    group = store()
    summary = stream.run(source, group, model, shard=args.shard)
    label = "Complete" if not parallel else f"Finished partition {args.shard}"
    print(label, summary, flush=True)


if __name__ == "__main__":
    main()
