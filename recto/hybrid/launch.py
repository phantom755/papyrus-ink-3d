"""MIT. Optional v2 launcher with a bounded device and host overlap pool.

Memory limits apply to the specified buffers only. Allow additional RAM for CT
decoding and I/O and additional device memory for the model and activations.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from filelock import FileLock

from exchange import stream
from layout import choose
import run as base
from output import InkVolume
from plan import blocks, section
from sources import Local, sha256

ROOT = Path(__file__).resolve().parent
MIB = 1024**2


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--scroll", help="listed scan, e.g. PHerc0211 or 0211")
    p.add_argument("--scan-set", choices=("original", "december"), default="original",
                   help="original volumes or the fixed December 2026 catalogue")
    p.add_argument("--umbilicus", type=Path, help="custom JSON with control_points in z, y, x")
    p.add_argument("--voxel-um", type=float, help="isotropic spacing of a custom scan")
    p.add_argument("--volume", required=True, help="local Zarr v2 group or level 0 array, or public for S3")
    p.add_argument("--output", type=Path, help="new directory for the output Zarr and integrity ledger")
    for axis in "zyx":
        p.add_argument("--" + axis, type=base.interval, help="START:STOP in global voxels, default full axis")
    p.add_argument("--device", default="cuda", help="cuda, cuda:N or cpu (slow)")
    p.add_argument("--weights", type=Path, default=base.RUNNER.parent / "weights")
    p.add_argument("--overlap-mib", type=int, default=1024, help="MiB for device overlap sums only")
    p.add_argument("--host-mib", type=int, default=8192, help="MiB for saved sums and four input slabs")
    p.add_argument("--device-only", action="store_true", help="keep all overlap sums on the compute device")
    p.add_argument("--radeon", action="store_true", help="use the optional Radeon backend")
    p.add_argument("--prefetch", action="store_true", help="read one slab ahead during inference")
    p.add_argument("--threads", type=int, default=2, help="CPU tensor threads")
    p.add_argument("--workers", type=int, default=6, help="public CT download threads")
    p.add_argument("--log", type=int, default=50, help="log every N evaluated crops, 0 disables")
    p.add_argument("--allow-sparse", action="store_true", help="accept missing zero-fill chunks in a local store")
    p.add_argument("--resume", action="store_true", help="verify and continue a matching hybrid run")
    p.add_argument("--plan", action="store_true", help="print the plan without loading the model or writing output")
    p.add_argument("--stop-file", type=Path, help="stop when this path exists, then use --resume")
    args = p.parse_args(argv)
    if (args.scan_set == "december" or args.volume == "public") and not args.scroll:
        p.error("the December catalogue and public streams require --scroll")
    if not args.plan and args.output is None:
        p.error("specify --output for inference")
    if args.overlap_mib <= 0 or args.host_mib <= 0:
        p.error("overlap and host budgets must be positive")
    if args.threads < 1 or args.log < 0 or not 1 <= args.workers <= 16:
        p.error("use --workers 1..16, --threads >= 1 and --log >= 0")
    if args.allow_sparse and args.volume == "public":
        p.error("--allow-sparse applies to local inputs only")
    return args


def implementation():
    files = base.implementation()
    for name in ("layout.py", "exchange.py", "launch.py"):
        files["hybrid/" + name] = sha256(ROOT / name)
    return files


def load_backend(device, radeon):
    if radeon:
        sys.path.insert(0, str(ROOT.parent / "radeon"))
        import predict
        predict.check_device(device)
        return predict.factory
    from predictor import load
    return load


def run(args, factory=None):
    ctrl, geo = base.resolve(args)
    row = geo["original"]
    src = base.open_input(args, row)
    try:
        if geo["shape"] and tuple(geo["shape"]) != tuple(src.shape):
            raise ValueError("scan dimensions disagree with selected volume")
        region = tuple(axis or (0, n) for axis, n in zip((args.z, args.y, args.x), src.shape))
        bounds = section(src.shape, region)
        dims = tuple(map(len, blocks(bounds, 128)))
        chosen = choose(dims, args.overlap_mib * MIB, args.host_mib * MIB,
                        allow_staging=not args.device_only)
        z, y, x = dims
        plan = dict(shape_zyx=src.shape, bounds_zyx=bounds, output_blocks=z*y*x,
                    distinct_crops=(z+1)*(y+1)*(x+1), scheduled_before_empty_skip=chosen.calls,
                    prefetch=args.prefetch, radeon=args.radeon, overlap=chosen.describe(),
                    sum_transfer_bytes_if_fresh=2*z*y*x*chosen.pair_bytes if chosen.stage else 0)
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
            factory = load_backend(device, args.radeon)
        out.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(out) + ".lock", timeout=0):
            if out.exists() and not args.resume:
                raise FileExistsError("output exists, pass --resume to check compatibility")
            model, signature = factory(args.weights, device)
            run_id = dict(
                source=src.source, geometry=geo, scan_set=args.scan_set, weights=signature,
                backend=device.type, torch=str(torch.__version__), code=implementation(), radeon=args.radeon,
                overlap="gaussian-sigma48-step128", tile=256,
            )
            with InkVolume(out, src.shape, bounds, run_id, args.resume) as sink:
                result = stream(src, sink, model, ctrl, bounds, chosen, device=device,
                                log=args.log, interrupt=stop, prefetch=args.prefetch)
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
