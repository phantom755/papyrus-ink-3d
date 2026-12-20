"""Projection and annotation scoring only. This module is never imported at inference."""

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-12)


def reference(folder):
    """PHerc. 1447 points on a two-pixel grid inside the published certainty mask."""
    import tifffile
    from PIL import Image

    folder = Path(folder)
    label = np.array(Image.open(folder / "labels/inklabels.png").convert("L"))
    mask = np.array(Image.open(folder / "labels/mask.png").convert("L")) > 0
    geo = np.stack([tifffile.imread(folder / "tifxyz" / f"{k}.tif") for k in "zyx"], -1)
    if label.shape != mask.shape or np.any(
        (np.array(mask.shape) - 1) // 4 >= np.array(geo.shape[:2])
    ):
        raise ValueError("Unexpected reference dimensions")
    valid = geo[..., 0] > 0
    points = np.where(valid[..., None], geo, 0.0)
    den = gaussian_filter(valid.astype("f"), 0.65)
    local = gaussian_filter(points, (0.65, 0.65, 0)) / np.maximum(
        1.0e-4, den[..., None]
    )
    n = unit(np.cross(np.gradient(local, axis=0), np.gradient(local, axis=1)))
    rc = np.argwhere(mask[::2, ::2]).astype(np.int32) * 2
    ok = binary_erosion(valid, iterations=2)[tuple((rc // 4).T)]
    rc = rc[ok]

    def interp(a):
        return np.stack(
            [
                map_coordinates(
                    a[..., k], rc.T.astype("f") / 4, order=1, mode="nearest"
                )
                for k in range(3)
            ],
            axis=1,
        )

    return {
        "rc": rc,
        "c": interp(geo),
        "norm": unit(interp(n)),
        "y": label[tuple(rc.T)],
    }


def group_points(positions, core):
    cells = positions // core
    dims = tuple(map(int, cells.max(axis=0) + 1))
    if cells.min() < 0:
        raise ValueError("Negative coordinates in reference data")
    keys = np.ravel_multi_index(cells.T, dims)
    order = keys.argsort(kind="stable")
    v = keys[order]
    for ix in np.split(order, 1 + np.flatnonzero(v[1:] != v[:-1])):
        yield tuple(map(int, cells[ix[0]])), ix


def sample_points(
    a, read_core, core=128, radius=6, development=None, exclusion_radius=224
):
    filters = [(development, exclusion_radius)]
    scores, masks = sample_regions(a, read_core, filters, core=core, radius=radius)
    return scores, masks[0]


def sample_regions(a, read_core, filters, core=128, radius=6, channels=None):
    """At evaluation time only, project the predicted volume onto a known surface.

    read_core(i) returns a native uint8 cube indexed by its global ZYX output
    chunk index. For ablations a channel dimension may follow the three axes.
    Each prediction is read once per region. Never infer missing
    predictions as negatives.
    """
    delta = np.arange(-radius, radius + 1, dtype=np.float32)
    coords = a["c"][:, None, :] + a["norm"][:, None, :] * delta[:, None]
    q = np.floor(coords + 0.5).astype(np.int32).reshape(-1, 3)
    del coords
    suffix = () if channels is None else (int(channels),)
    scores = np.empty((len(q),) + suffix, np.uint8)
    heldout = [np.ones(len(q), bool) for _ in filters]
    trees = [
        (cKDTree(pts) if pts is not None else None, margin) for pts, margin in filters
    ]
    for block, ix in group_points(q, core):
        image = read_core(block)
        if image is None:
            raise ValueError(f"Missing prediction at block {block}")
        if image.shape != (core, core, core) + suffix or image.dtype != np.uint8:
            raise ValueError("Expected native uint8 scores in a complete output core")
        scores[ix] = image[tuple((q[ix] % core).T)]
        center = np.asarray(block) * core + core // 2
        for keep, (tree, exclusion_radius) in zip(heldout, trees, strict=True):
            if tree is None:
                continue
            dist = tree.query(center, p=np.inf)[0]
            # A 256-voxel development cube and 192-voxel final cube have no
            # voxels in common when their centers differ by >=224 on some axis.
            # A 128-voxel reference window with an 8-voxel halo uses 168.
            if dist < exclusion_radius:
                keep[ix] = False
    shape = (len(a["c"]), len(delta))
    return scores.reshape(shape + suffix), [
        keep.reshape(shape).all(1) for keep in heldout
    ]


def metrics(truth, score):
    """Tie-aware area under ROC and average precision, all equal scores grouped."""
    order = np.argsort(-score.astype(np.float64), kind="stable")
    y = truth[order].astype(bool)
    if not len(y) or y.all() or not y.any():
        raise ValueError("Both reference classes are required")
    v = score[order]
    ends = np.flatnonzero(np.r_[v[1:] != v[:-1], True])
    tp = np.cumsum(y)[ends]
    fp = ends + 1 - tp
    tpr = tp / tp[-1]
    fpr = fp / fp[-1]
    area = np.trapezoid(np.r_[0, tpr], np.r_[0, fpr])
    ap = np.sum(np.diff(np.r_[0, tpr]) * tp / (ends + 1))
    return {"roc_auc": float(area), "average_precision": float(ap)}


def summarize(y, slabs, radius=5):
    middle = slabs.shape[1] // 2
    if radius < 0 or radius > middle:
        raise ValueError("Radius is outside the sampled slab")
    y = y > 127
    local = slabs[:, middle - radius : middle + radius + 1]
    peak = local.max(1)
    support = peak > 0
    result = {
        "points": len(y),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "supported": float(support.mean()),
        "supported_positives": float(support[y].mean()),
        "supported_negatives": float(support[~y].mean()),
        "max_score": metrics(y, peak),
    }
    mean = local.sum(1) / np.maximum(1, (local > 0).sum(1))
    result["mean_nonzero"] = metrics(y, mean)
    if y[support].any() and not y[support].all():
        result["supported_only_max"] = metrics(y[support], peak[support])
    return result
