"""Re-evaluate the fixed raw-cube model on the two published PHerc. 1447 masks.

Study geometry determines which model outputs to measure. The model receives
a raw cube and cannot see this code's annotation, mask, pose or scoring data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from papyrus_ink import evaluation as ev
from papyrus_ink import exclusions, stream, weights

DOCS = Path(__file__).resolve().parent / "docs"
REF = (
    "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/"
    "resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317/"
)
RAW = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/"
    "20250521151220-8.640um-1.2m-116keV-masked.zarr/0/"
)
SHAPE = (24297, 8343, 8343)


def download(url, path, size, digest=None):
    """Cache immutable public inputs. A failed GET must never become a blank chunk."""
    import requests

    if path.is_file():
        if path.stat().st_size != size:
            raise ValueError(f"Unexpected file size at {path}")
        if digest:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected SHA-256 at {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=(15, 90))
            response.raise_for_status()
            buf = response.content
            if len(buf) != size or (
                digest and hashlib.sha256(buf).hexdigest() != digest
            ):
                raise ValueError("Unexpected download size or digest")
            tag = response.headers.get("ETag", "").strip('"')
            if (
                url.startswith("https://vesuvius-challenge-open-data.s3.amazonaws.com/")
                and len(tag) == 32
                and hashlib.md5(buf, usedforsecurity=False).hexdigest() != tag
            ):
                raise ValueError("CT chunk differs from the S3 object tag")
            break
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as f:
        f.write(buf)
    Path(f.name).replace(path)


class PublicCT:
    """Read only required 128³ chunks at the native level."""

    def __init__(self, directory, raw_url=RAW, shape=SHAPE):
        self.url = raw_url
        self.shape = tuple(shape)
        self.root = directory
        self.chunk = lru_cache(128)(self._chunk)

    def _chunk(self, z, y, x):
        name = f"{z}/{y}/{x}"
        f = self.root / name
        download(self.url + name, f, 128**3)
        return np.fromfile(f, dtype="u1").reshape((128,) * 3)

    def __getitem__(self, sl):
        import itertools

        lo = np.array([s.start for s in sl])
        hi = np.array([s.stop for s in sl])
        out = np.empty(hi - lo, "u1")
        blocks = [
            range(a // 128, (b + 127) // 128) for a, b in zip(lo, hi, strict=True)
        ]
        for pos in itertools.product(*blocks):
            origin = np.array(pos) * 128
            left = np.maximum(origin, lo)
            right = np.minimum(origin + 128, hi)

            def sub(offset, left=left, right=right):
                return tuple(map(slice, left - offset, right - offset))

            out[sub(lo)] = self.chunk(*pos)[sub(origin)]
        return out


def predict_reader(raw, model, cache):
    """Run the unmodified tiler once per distinct native output tile."""
    edge, margin = stream.EDGE, stream.HALO
    count = 0

    def read(index):
        nonlocal count
        f = cache / f"block_{index[0]:03d}_{index[1]:03d}_{index[2]:03d}.npy"
        if f.exists():
            return np.load(f, allow_pickle=False)
        x = stream.read_tile(raw, index)
        ink = model(x)
        block = np.rint(
            np.clip(
                ink[
                    margin : edge - margin,
                    margin : edge - margin,
                    margin : edge - margin,
                ],
                0,
                1,
            )
            * 255
        ).astype("u1")
        temp = f.with_suffix(".part")
        with temp.open("wb") as handle:
            np.save(handle, block)
        temp.replace(f)
        count += 1
        if count == 1 or count % 25 == 0:
            print("New predictions", count, flush=True)
        return block

    return read


def score(read, annotations, windows=None):
    boxes = exclusions.centers(windows, "PHerc1447") if windows is not None else None
    dev = np.loadtxt(DOCS / "development-centres.txt", dtype=int, ndmin=2)
    result = {}
    for winding in ["w058", "w060"]:
        a = ev.reference(annotations / winding)
        slabs, (unseen, outside) = ev.sample_regions(
            a, read, [(dev, 224), (boxes, 168)]
        )
        row = {}
        selections = [
            ("all", np.ones(len(unseen), bool)),
            ("spatially_separate", unseen),
        ]
        if boxes is not None:
            selections.append(("outside_both", unseen & outside))
        for split, mask in selections:
            row[split] = {
                str(r): ev.summarize(a["y"][mask], slabs[mask], r) for r in (3, 5)
            }
        result[winding] = row
        print(winding, json.dumps(row, indent=2), flush=True)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--work",
        type=Path,
        required=True,
        help="Private cache and metrics directory. Use a fresh directory after any change to code or weights.",
    )
    cli.add_argument(
        "--references", type=Path, help="Dataset root containing w058/ and w060/"
    )
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--source", type=Path, help="Local level-0 raw CT for PHerc. 1447"
    )
    source.add_argument(
        "--public-ct",
        action="store_true",
        help="Fetch small regions from the official public CT. Read the data terms first.",
    )
    cli.add_argument("--weights", type=Path, default=weights.DEFAULT)
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = cli.parse_args()
    work = args.work
    work.mkdir(exist_ok=True, parents=True)
    refs = args.references
    if refs is None:
        if not args.public_ct:
            cli.error("Supply --references for an offline run")
        refs = work / "reference"
        for item in json.loads((DOCS / "reference-files.json").read_text()):
            name = item["file"]
            download(REF + name, refs / name, item["size"], item["sha256"])
    raw = (
        PublicCT(work / "native") if args.public_ct else stream.open_source(args.source)
    )
    if tuple(raw.shape) != SHAPE:
        raise ValueError("Expected PHerc. 1447 at the original level")
    stream.check_spacing(8.64)
    outputs = work / "predictions"
    outputs.mkdir(exist_ok=True)
    from papyrus_ink.crop import InkModel

    model = InkModel(args.weights, args.device)
    result = score(
        predict_reader(raw, model, outputs),
        refs,
        args.weights / "mini" / "windows.json",
    )
    (work / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
