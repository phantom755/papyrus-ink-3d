"""Optional offline check of all converted networks against the original v2 on CPU."""
import argparse
import json
from pathlib import Path

import torch

import predict
from planes import prepare


def responses(model, cube, planes):
    return {
        "M7": model.surface(cube),
        "Argus": model.ink(planes).sigmoid(),
        "Reader V4": model.other(planes).sigmoid(),
    }


@torch.inference_mode()
def check(directory):
    torch.manual_seed(812)
    model, _ = predict.load(directory, torch.device("cpu"))
    generator = torch.Generator().manual_seed(24601)
    # Small nonconstant fixtures exercise the complete encoder and decoder.
    cube = torch.randint(0, 256, (1, 64, 64, 64), dtype=torch.uint8, generator=generator)
    rays = torch.randn(2, 17, 64, 64, generator=generator)
    before = responses(model, cube, rays)
    geometry = model.depth
    prepare(model)
    if model.depth is not geometry:
        raise RuntimeError("the depth estimator changed")
    after = responses(model, cube, rays)
    metrics = {}
    for name, a in before.items():
        b = after[name]
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.001)
        error = (b - a).abs()
        metrics[name] = {"values": a.numel(), "mean": float(error.mean()), "max": float(error.max())}
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "weights")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(check(args.weights), indent=2))
