"""Sensitivity analysis relative to the published ATLAS-mini-H allowed split."""

import hashlib
import json
from pathlib import Path

import numpy as np

URL = (
    "https://raw.githubusercontent.com/AlexanderSychev2005/atlas-mini-h-allowed/"
    "74d49df3d3d7ece5c088e7b536e5d89a8ce7d66d/results/windows.json"
)
DIGEST = "db85c2053ee7e9637d48fc2fbc9c5c6be60cebb42befc015353bc5f72755b35c"
SIZE = 3456380


def centers(filename, identifier):
    """All published train and validation boxes, once, in array ZYX order."""
    b = Path(filename).read_bytes()
    if hashlib.sha256(b).hexdigest() != DIGEST:
        raise ValueError("Unexpected surface model manifest")
    rows = json.loads(b)
    selected = [r["low"][::-1] for r in rows if r["scroll"] == identifier]
    if not selected:
        raise ValueError(f"No reference boxes for {identifier}")
    return np.array(selected, dtype=int) + 64
