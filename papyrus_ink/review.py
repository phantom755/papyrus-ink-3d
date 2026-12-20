"""Private visualization of the exact scored samples after inference, with no smoothing."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .reference841 import SEGMENTS


def encode(rc, shape, peak, span):
    """RGB bytes encode score, span and sample membership without interpolation."""
    if len(rc) != len(peak) or len(rc) != len(span):
        raise ValueError("Inconsistent point counts")
    if (rc < 0).any() or (rc >= shape).any() or np.prod(shape) > 10000000:
        raise ValueError("Bad raster bounds")
    image = np.zeros((*shape, 3), dtype=np.uint8)
    image[tuple(rc.T)] = np.column_stack((peak, span, np.full_like(peak, 255)))
    if np.count_nonzero(image[..., 2]) != len(rc):
        raise ValueError("Repeated display locations")
    data = io.BytesIO()
    Image.fromarray(image).save(data, "PNG", compress_level=2)
    return base64.b64encode(data.getvalue()).decode("ascii")


def bounds(code, name, rc):
    if code == "0841":
        for p in SEGMENTS[name]:
            local = rc - p
            mask = ((local >= 0) & (local < 104)).all(1)
            yield p, (104, 104), 1, mask
    elif code == "1447":
        if np.any(rc % 2):
            raise ValueError("Expected even sample positions")
        p = rc.min(0)
        shape = (rc.max(0) - p) // 2 + 1
        yield tuple(map(int, p)), tuple(map(int, shape)), 2, np.ones(len(rc), bool)
    else:
        raise ValueError("Unexpected source")


def panels(code, name, a, slabs, radius):
    """Use exactly the same support, score byte and half-width as compare.measure."""
    middle = slabs.shape[1] // 2
    if (
        not 1 <= radius <= middle
        or slabs.shape != (len(a["rc"]), 2 * middle + 1, 4)
        or slabs.dtype != np.uint8
    ):
        raise ValueError("Unexpected ablation shape")
    s = slabs[:, middle - radius : middle + radius + 1]
    out = []
    for origin, shape, step, mask in bounds(code, name, a["rc"]):
        rc = (a["rc"][mask] - origin) // step
        truth = (a["y"][mask] > 127).astype("u1") * 255
        images = [encode(rc, shape, truth, np.zeros_like(truth))]
        for i in range(4):
            arm = s[mask, :, i]
            peak = arm.max(1)
            close = arm.astype("f") >= peak[:, None] * np.float32(0.8)
            span = 2 * radius - close.argmax(1) - close[:, ::-1].argmax(1)
            span[peak == 0] = 0
            images.append(encode(rc, shape, peak, span.astype("u1")))
        out.append(
            {
                "name": name,
                "origin": origin,
                "shape": shape,
                "step": step,
                "count": len(rc),
                "positive": int((truth > 0).sum()),
                "radius": radius,
                "images": images,
            }
        )
    if sum(p["count"] for p in out) != len(a["rc"]):
        raise ValueError("Displayed points differ from scored points")
    return out


def write(path, code, views):
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    marker = "/*PANELS*/null"
    if template.count(marker) != 1 or not views:
        raise ValueError("Cannot assemble the private comparison")
    data = json.dumps(
        {"code": code, "views": views}, separators=(",", ":"), allow_nan=False
    )
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(template.replace(marker, data.replace("<", r"\u003c")))
