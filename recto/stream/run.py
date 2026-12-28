"""Optional streaming scheduler and December inputs for the unchanged Papyrus Ink 3D v2 detector. MIT."""
import argparse
import json
import math
from pathlib import Path
import sys

from filelock import FileLock
import torch

from _runner import HERE, RUNNER
from buffers import live_blocks, stream
from output import InkVolume
from plan import blocks, section
from sources import geometry, Local, Public, sha256


def interval(value):
    a, sep, b = value.partition(":")
    if not sep or not a.isdecimal() or not b.isdecimal() or int(b) <= int(a):
        raise argparse.ArgumentTypeError("use nonempty START:STOP with STOP excluded")
    return int(a), int(b)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scroll", help="listed scan, e.g. PHerc0211 or 0211")
    p.add_argument("--scan-set", choices=("original", "december"), default="original",
                   help="original volumes or the fixed December 2026 catalogue")
    p.add_argument("--umbilicus", type=Path, help="custom JSON with control_points in z, y, x")
    p.add_argument("--voxel-um", type=float, help="isotropic spacing of a custom scan")
    p.add_argument("--volume", required=True, help="local Zarr v2 group or level 0 array, or public for S3")
    p.add_argument("--output", type=Path, help="new directory for the output Zarr and integrity ledger")
    for axis in "zyx":
        p.add_argument("--" + axis, type=interval, help="START:STOP in global voxels, default full axis")
    p.add_argument("--device", default="cuda", help="cuda, cuda:N or cpu (slow)")
    p.add_argument("--weights", type=Path, default=RUNNER.parent / "weights")
    p.add_argument("--group", type=int, default=12, help="lateral group in 128-voxel blocks, default 12")
    p.add_argument("--prefetch", action="store_true", help="read one slab ahead during inference")
    p.add_argument("--threads", type=int, default=2, help="CPU tensor threads")
    p.add_argument("--workers", type=int, default=6, help="public CT download threads")
    p.add_argument("--log", type=int, default=50, help="log every N evaluated crops, 0 disables")
    p.add_argument("--allow-sparse", action="store_true", help="accept missing zero-fill chunks in a local store")
    p.add_argument("--resume", action="store_true", help="verify and continue a matching stream run")
    p.add_argument("--plan", action="store_true", help="print the plan without loading the model or writing output")
    p.add_argument("--stop-file", type=Path, help="stop when this path exists, then use --resume")
    args = p.parse_args(argv)
    if (args.scan_set == "december" or args.volume == "public") and not args.scroll:
        p.error("the December catalogue and public streams require --scroll")
    if not args.plan and args.output is None:
        p.error("specify --output for inference")
    if not 1 <= args.group <= 24 or args.threads < 1 or args.log < 0 or not 1 <= args.workers <= 16:
        p.error("use --group 1..24, --workers 1..16, --threads >= 1 and --log >= 0")
    if args.allow_sparse and args.volume == "public":
        p.error("--allow-sparse applies to local inputs only")
    return args


def describe(shape, bounds, group, prefetch=False):
    z, y, x = map(len, blocks(bounds, 128))
    u, v = math.ceil(y / group), math.ceil(x / group)
    h, w = min(y, group), min(x, group)
    return dict(
        shape_zyx=shape, bounds_zyx=bounds, group=group,
        output_blocks=z*y*x, output_uncompressed_bytes=z*y*x*128**3,
        distinct_crops=(z+1)*(y+1)*(x+1),
        scheduled_before_empty_skip=(z+1)*(y+u)*(x+v),
        padded_input_bytes_upper_bound=(z+2)*(y+2*u)*(x+2*v)*128**3,
        overlap_buffer_upper_bound_bytes=live_blocks(h, w)*2*128**3*4,
        input_slab_bytes=(h+2)*(w+2)*128**3, prefetch=bool(prefetch),
    )


def resolve(args):
    if args.scan_set == "december":
        from reconstructions import december
        with december() as root:
            return geometry(root, args.scroll, args.umbilicus, args.voxel_um)
    return geometry(RUNNER.parent / "upstream", args.scroll, args.umbilicus, args.voxel_um)


def open_input(args, row):
    if args.volume != "public":
        return Local(args.volume, args.allow_sparse)
    if row["volume"].endswith(".vcd3d.zarr/0"):
        from packed import Packed
        return Packed(row, args.workers)
    return Public(row, args.workers)


def implementation():
    """Avoid mixing old and new launchers when verifying interrupted output."""
    files = {
        folder.name + "/" + p.name: sha256(p)
        for folder in (RUNNER, HERE)
        for p in sorted(folder.glob("*.py")) if not p.name.startswith("test_")
    }
    files["stream/reconstructions.json"] = sha256(HERE / "reconstructions.json")
    return files


def run(args, factory=None):
    ctrl, geo = resolve(args)
    row = geo["original"]
    src = open_input(args, row)
    try:
        if geo["shape"] and tuple(geo["shape"]) != tuple(src.shape):
            raise ValueError("scan dimensions disagree with selected volume")
        region = tuple(axis or (0, n) for axis, n in zip((args.z, args.y, args.x), src.shape))
        bounds = section(src.shape, region)
        plan = describe(src.shape, bounds, args.group, args.prefetch)
        if row:
            plan.update(scan_set=args.scan_set, volume=row["volume"])
        print(json.dumps(plan, indent=2), flush=True)
        if args.plan:
            return plan

        def stop():
            return args.stop_file is not None and args.stop_file.exists()

        if stop():
            raise InterruptedError("stop file present")
        out = args.output.resolve()
        if isinstance(src, Local) and (src.p == out or out.is_relative_to(src.p) or src.p.is_relative_to(out)):
            raise ValueError("keep input and output in separate directories")
        torch.set_num_threads(args.threads)
        device = torch.device(args.device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("unsupported device")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable, run on a GPU host or select --device cpu")
        if factory is None:
            from predictor import load
            factory = load
        out.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(out) + ".lock", timeout=0):
            if out.exists() and not args.resume:
                raise FileExistsError("output exists, pass --resume to check compatibility")
            model, signature = factory(args.weights, device)
            run_id = dict(
                source=src.source, geometry=geo, scan_set=args.scan_set, weights=signature,
                backend=device.type, torch=str(torch.__version__), code=implementation(),
                overlap="gaussian-sigma48-step128", tile=256,
            )
            with InkVolume(out, src.shape, bounds, run_id, args.resume) as sink:
                result = stream(src, sink, model, ctrl, bounds, args.group, 128, device,
                                args.log, stop, args.prefetch)
                result["verified"] = sink.verify()
                if result["verified"] != plan["output_blocks"]:
                    raise RuntimeError("incomplete verification")
            print(json.dumps(result, indent=2), flush=True)
            return result
    finally:
        src.close()


def main(argv=None):
    try:
        run(arguments(argv))
    except (KeyboardInterrupt, InterruptedError):
        print("Stopped. Use the same command with --resume to continue.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
