"""Audit the public ATLAS-mini-H allowed manifest in native CT voxels."""

import json
from collections import Counter
from pathlib import Path

from . import exclusions, weights

REGISTRY = Path(__file__).resolve().parents[1] / "docs" / "volumes.json"
SIDE = 128
HALO = 8


def verify_boxes(rows, registry):
    """Use half-open bounds, rounding the reserved start toward lower Z."""
    counts = Counter()
    scans = {}
    reserved = {}
    for name, entry in registry.items():
        reserved[name] = {
            "train": 0,
            "validation": 0,
            "start_z": 2 * entry["shape_zyx"][0] // 3,
            "max_stop_z_with_halo": 0,
        }
    for r in rows:
        name, url, low, part = (r[key] for key in ("scroll", "scan", "low", "part"))
        if (
            part not in ("train", "validation")
            or len(low) != 3
            or any(type(n) is not int or n < 0 for n in low)
        ):
            raise ValueError("Invalid ATLAS window")
        if scans.setdefault(name, url) != url:
            raise ValueError("Conflicting scans for the same scroll")
        counts[part] += 1
        if name not in registry:
            continue
        entry = registry[name]
        if entry["scan"] != url:
            raise ValueError(f"Unverified alternate scan for {name}")
        if any(
            n + SIDE > s for n, s in zip(low[::-1], entry["shape_zyx"], strict=True)
        ):
            raise ValueError(f"Window outside {name}")
        stop = low[2] + SIDE + HALO
        result = reserved[name]
        if stop > result["start_z"]:
            raise ValueError(f"Reserved-region overlap on {name} at {low}")
        result[part] += 1
        result["max_stop_z_with_halo"] = max(result["max_stop_z_with_halo"], stop)
    return {"counts": dict(counts), "scans": scans, "listed_volumes": reserved}


def manifest(root, download=False):
    path = weights.obtain(
        Path(root) / "mini" / "windows.json",
        exclusions.URL,
        {"bytes": exclusions.SIZE, "sha256": exclusions.DIGEST},
        download,
    )
    rows = json.loads(path.read_bytes())
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    report = verify_boxes(rows, registry)
    listed = report["listed_volumes"]
    if (
        report["counts"] != {"train": 16498, "validation": 600}
        or len(report["scans"]) != 28
        or len(listed) != 13
        or sum(r["train"] for r in listed.values()) != 8075
        or sum(r["validation"] for r in listed.values()) != 297
        or not all(r["train"] + r["validation"] for r in listed.values())
    ):
        raise ValueError("Unexpected counts for the pinned release")
    report["sha256"] = exclusions.DIGEST
    report["coordinates"] = exclusions.URL
    return report
