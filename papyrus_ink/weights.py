"""Fetch only the three upstream checkpoints pinned in checkpoints.json."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

DEFAULT = Path(os.environ.get("INK_WEIGHTS", "weights"))
MANIFEST = Path(__file__).with_name("checkpoints.json")


def records():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def check(path, item):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python assemble.py --download for the same weight directory."
        )
    if path.stat().st_size != item["bytes"]:
        raise ValueError(f"File size differs from the pinned release for {path}")
    with path.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    if fingerprint != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def fetch(root, item, allow_download=False):
    dest = Path(root) / item["id"] / item["filename"]
    url = "https://huggingface.co/{repository}/resolve/{revision}/{filename}".format(
        **item
    )
    return obtain(dest, url, item, allow_download)


def obtain(dest, url, item, allow_download=False):
    if not allow_download or dest.exists():
        return check(dest, item)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("Fetching", url, flush=True)
    with NamedTemporaryFile(dir=dest.parent, suffix=".partial", delete=False) as f:
        scratch = Path(f.name)
        try:
            with urlopen(
                Request(url, headers={"User-Agent": "papyrus-ink-3d/1"}), timeout=120
            ) as source:
                shutil.copyfileobj(source, f, length=2**20)
        except BaseException:
            f.close()
            scratch.unlink(missing_ok=True)
            raise
    try:
        check(scratch, item)
        scratch.replace(dest)
    finally:
        scratch.unlink(missing_ok=True)
    return dest


def verified(root=DEFAULT, download=False):
    return {item["id"]: fetch(root, item, download) for item in records()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=DEFAULT)
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    for key, path in verified(args.weights, not args.check_only).items():
        print("Verified", key, path)
