"""MIT. Opt-in Radeon entry point for the v2 streaming runner.

Usage from recto: python radeon/predict.py --help
On ROCm, the PyTorch device name is cuda. No weights are changed on disk.
"""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
STREAM = ROOT.parent / "stream"
if not (STREAM / "run.py").is_file():
    raise RuntimeError("Keep the radeon directory next to the v2 stream and runner directories.")
sys.path.insert(0, str(STREAM))
import run as streaming
import planes
from predictor import load
from sources import sha256


def check_device(device):
    if device.type != "cuda" or not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Radeon inference requires ROCm PyTorch and a working HIP GPU. "
                           "Use --device cuda on ROCm. See radeon/README.md.")


def identity():
    # The streaming runner ties each output to the weight and source signatures.
    # Include this backend so it cannot reopen standard or earlier Radeon outputs.
    return {f"radeon/{name}": sha256(ROOT / name) for name in ("predict.py", "planes.py")}


def factory(directory, device):
    check_device(device)
    detector, weights = load(directory, device)
    if not detector.mixed:
        raise RuntimeError("This backend requires mixed precision on the selected GPU.")
    return planes.prepare(detector), {**weights, **identity()}


def main(argv=None):
    args = streaming.arguments(argv)
    if not args.plan:
        check_device(torch.device(args.device))
    try:
        streaming.run(args, factory)
    except (InterruptedError, KeyboardInterrupt):
        print("Stopped. Use the same Radeon command with --resume to continue.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
