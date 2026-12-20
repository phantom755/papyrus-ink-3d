"""Rebuild and audit a fixed ensemble. There is no fitted training stage.

This is the entire model construction procedure for Papyrus Ink 3D. All
learned tensors come from the individually pinned public releases.
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from papyrus_ink import auxiliary, weights
from papyrus_ink.audit import manifest
from papyrus_ink.networks import M7, Reader

HERE = Path(__file__).resolve().parent


def training_segments(config):
    rows = []
    for source in config["datasets"]:
        for name in source["segments"]:
            rows.append(
                {
                    "scroll": str(source["sampling_scroll"]),
                    "segment": name,
                    "physical_segment": source["sampling_physical_segment_keys"][name],
                    "family": source["source_family"],
                }
            )
    return rows


def audit(directory, download=False):
    torch.manual_seed(0)
    files = weights.verified(directory, download)
    with (HERE / "docs" / "reader-sources.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reference = list(csv.DictReader(f))
    report = {
        "new_training_regions": [],
        "new_fitted_parameters": 0,
        "initialization_seed": 0,
        "components": weights.records(),
    }
    for item in report["components"]:
        key = item["id"]
        if key == "surface_m7_nnunet":
            net = M7(files[key])
        else:
            net = Reader(files[key])
            found = training_segments(net.config)
            if found != reference:
                raise ValueError(
                    f"Reader sources in {key} differ from the submitted manifest."
                )
            item["configured_segments"] = len(found)
        net.eval()
        print("Verified", key, item["sha256"], flush=True)
        del net
    report["restricted_surface_windows"] = manifest(directory, download)
    net = auxiliary.construct(*auxiliary.verified(directory, download))
    report["restricted_surface_sources"] = auxiliary.records()
    report["restricted_surface_parameters"] = sum(p.numel() for p in net.parameters())
    print("Verified restricted ATLAS-mini-H, DINOvol and window manifest", flush=True)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=weights.DEFAULT)
    cli.add_argument(
        "--download", action="store_true", help="Fetch any missing public checkpoints"
    )
    cli.add_argument(
        "--report", type=Path, help="Optional new JSON file for the audit result"
    )
    args = cli.parse_args()
    result = audit(args.weights, args.download)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    print("Assembly verified. No data fitting or fine-tuning is performed.")


if __name__ == "__main__":
    main()
