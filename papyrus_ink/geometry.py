"""Convert a cube-local recto response to local monotone surface patches."""

from dataclasses import dataclass

import cc3d
import numpy as np
import scipy.ndimage as ndi


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-7)


def eye(normal):
    n = unit(normal)
    up = np.array([1, 0, 0]) if abs(n[0]) < 0.96 else np.array([0, 1, 0])
    y = unit(up - (up @ n) * n)
    x = np.cross(n, y)
    return np.asarray([y, x, n], np.float32)


def samples(data, coords, order=1):
    return ndi.map_coordinates(
        data, np.moveaxis(coords, -1, 0), order=order, mode="nearest", output=np.float32
    )


@dataclass
class Chart:
    size: int
    center: np.ndarray
    axes: np.ndarray
    depth: np.ndarray
    weight: np.ndarray
    surface: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    pts: np.ndarray
    confidence: np.ndarray
    resid: np.ndarray
    sym: float

    def render(self, ct, steps=range(-8, 9), offset=0):
        return np.stack(
            [
                samples(ct, self.surface + np.float32(t + offset) * self.normal)
                for t in steps
            ]
        )

    def describe(self):
        return [
            len(self.pts),
            np.round(self.axes[-1], 2).tolist(),
            np.round(np.quantile(np.abs(self.resid), [0.5, 0.9, 0.99]), 2).tolist(),
            round(float((self.weight > 0.1).mean()), 3),
            round(float(self.sym), 3),
        ]


def project(pts, probs, anchor, n, ct, size, blur=1.6):
    a = eye(n)
    p = (pts.astype(np.float32) - anchor) @ a.T
    depth = p[:, 2].copy()
    uv = p[:, :2].copy() + (size - 1) * 0.5
    uv0 = np.rint(uv).astype("i")
    ok = ((uv0 >= 0) & (uv0 < size)).all(-1)
    if ok.sum() < 384:
        return None
    pts = pts[ok]
    probs = probs[ok]
    depth = depth[ok]
    uv0 = uv0[ok]
    uv = uv[ok]
    ix = uv0[:, 0] * size + uv0[:, 1]

    def binval(v):
        return np.bincount(ix, v, minlength=size * size).reshape(size, size).astype("f")

    den0 = binval(probs)
    L = ndi.gaussian_filter(den0, blur)
    h = ndi.gaussian_filter(binval(probs * depth), blur) / np.maximum(0.001, L)
    res = depth - samples(h, uv)
    if np.abs(res).max() > 3:
        w = probs * np.exp(-0.5 * (res / 2.4) ** 2)
        L = ndi.gaussian_filter(binval(w), blur)
        h = ndi.gaussian_filter(binval(w * depth), blur) / np.maximum(0.001, L)
    good = L > 0.09
    if good.sum() < 96:
        return None
    if not good.all():
        near = ndi.distance_transform_edt(
            ~good, return_distances=False, return_indices=True
        )
        h = h[tuple(near)]
    h = ndi.gaussian_filter(h, 0.85)
    res = depth - samples(h, uv)
    y, x = np.indices((size, size), dtype=np.float32) - (size - 1) * 0.5
    surface = anchor + np.stack([y, x, h], -1) @ a
    gy, gx = np.gradient(ndi.gaussian_filter(h, 1.25))
    norm = unit(a[2] - gy[..., None] * a[0] - gx[..., None] * a[1]).astype("f")
    ok = L > 0.6
    centers = surface[ok][::7]
    ns = norm[ok][::7]
    if len(centers) < 20:
        return None
    # Orient the normal toward the denser side, without using an external winding.
    sym = (
        np.mean(
            sum(
                samples(ct, centers + float(t) * ns)
                - samples(ct, centers - float(t) * ns)
                for t in (2, 4, 6)
            )
        )
        / 3
    )
    if sym < 0:
        norm = -norm
    return Chart(size, anchor, a, h, L, surface, norm, uv, pts, probs, res, sym)


def seedgroups(prob, seed=0.87, floor=0.32, minseed=192, reach=5):
    # Preserve seed labels. Expand by a single face step per pass.
    ids, n = cc3d.connected_components(prob >= seed, connectivity=6, return_N=True)
    if not n:
        return ids
    cnt = np.bincount(ids.ravel())
    keep = cnt >= minseed
    keep[0] = False
    idx = np.where(keep, np.cumsum(keep), 0).astype("i")
    ids = idx[ids]
    pad = np.pad(ids, 1, mode="constant")
    free = np.flatnonzero(np.pad((ids == 0) & (prob >= floor), 1)).astype("i")
    ls = pad.ravel()
    y, x = pad.strides[:2]
    y //= pad.itemsize
    x //= pad.itemsize
    for i in range(reach):
        if not len(free):
            break
        v = ls[free - 1]
        # Deterministic tie break favours a lower seed number.
        for shift in (1, -x, x, -y, y):
            u = ls[free + shift]
            v = np.where((v == 0) | ((u > 0) & (u < v)), u, v)
        ls[free] = v
        free = free[v == 0]
    return np.ascontiguousarray(pad[1:-1, 1:-1, 1:-1])


def components(
    ct, prob, ids, size=None, inner=128, minpoints=448, blur=1.6, failed=None
):
    target = ct.shape[0] if size is None else size
    center = (np.array(ct.shape, dtype="f") - 1) * 0.5
    out = []
    sizes = np.bincount(ids.ravel())
    for i, sl in enumerate(ndi.find_objects(ids), 1):
        if sizes[i] < minpoints:
            continue
        pts = np.argwhere(ids[sl] == i).astype(np.int32) + np.array(
            [s.start for s in sl], np.int32
        )
        inside = np.all(np.abs(pts - center) < inner / 2 + 3, axis=1)
        if inside.sum() < minpoints // 3:
            continue
        vals = prob[tuple(pts.T)].astype("f")
        w = vals * np.exp(-0.5 * (((pts - center) / (inner * 0.45)) ** 2).sum(1))
        c = np.average(pts, axis=0, weights=w).astype("f")
        q = pts.astype("f") - c
        ev, vec = np.linalg.eigh((q.T * w) @ q / w.sum())
        if ev[1] < 20:
            continue
        normal = vec[:, 0].astype("f")
        if normal[np.argmax(abs(normal))] < 0:
            normal = -normal
        anchor = center + normal * ((c - center) @ normal)
        r = project(pts, vals, anchor, normal, ct, target, blur=blur)
        if r is not None:
            out.append(r)
        elif failed is not None and len(pts) >= 1024:
            # Robust fitting may reject all points between two parallel leaves.
            failed.add(i)
    return out


def vote(fs):
    if not fs:
        return np.empty(0)
    a = np.stack([f.axes[2] for f in fs]).astype("f")
    s = np.asarray([f.sym for f in fs], np.float32)
    w = np.asarray(
        [min(np.count_nonzero(f.weight > 0.25), 25000) for f in fs], np.float32
    )
    w *= np.asarray([np.mean(abs(f.resid) < 3) ** 2 for f in fs], np.float32)
    k = (a @ a.T) ** 3
    norm = abs(k) @ w
    return k @ (w * np.clip(s, -16, 16)) / np.maximum(norm, 1.0)


def orient(fs, consensus=1.5):
    v = vote(fs)
    for f, d in zip(fs, v):
        if f.sym * (f.sym + consensus * d) < 0:
            f.normal = -f.normal
            f.sym = -f.sym
    return fs


def repair_components(ct, prob, ids, fields, inner=128, failed=()):
    """Try to separate a merged component using only its original support."""

    def owner(f):
        return int(ids[tuple(f.pts[0])])

    def supported(f):
        return int(np.count_nonzero(abs(f.resid) < 3.0))

    candidates = {}
    for f in fields:
        rejected = len(f.resid) - supported(f)
        if rejected >= 640 and rejected >= 0.14 * len(f.resid):
            candidates[owner(f)] = f
    candidates.update({k: None for k in failed})
    if not candidates:
        return fields

    regions = ndi.find_objects(ids)
    trial_ids = np.zeros_like(ids, dtype=np.int32)
    last = 0
    for key in candidates:
        box = regions[key - 1]
        masked = np.where(ids[box] == key, prob[box], 0.0)
        # Separate high-confidence cores compete only inside the previous owner.
        refined = seedgroups(masked, seed=0.94, floor=0.32, minseed=96, reach=10)
        n = int(refined.max())
        if n < 2:
            continue
        valid = refined > 0
        trial_ids[box][valid] = refined[valid] + last
        last += n
    if not last:
        return fields

    proposals = {k: [] for k in candidates}
    for f in components(ct, prob, trial_ids, inner=inner):
        proposals[owner(f)].append(f)
    accepted = {}
    for key, subset in proposals.items():
        old = supported(candidates[key]) if candidates[key] is not None else 0
        if len(subset) >= 2 and sum(map(supported, subset)) > old * 1.04 + 96:
            accepted[key] = subset
    result = [a for f in fields for a in accepted.get(owner(f), [f])]
    for key in sorted(failed):
        result.extend(accepted.get(key, []))
    return result


def charts(ct, prob, inner=128):
    ids = seedgroups(prob)
    failed = set()
    fields = components(ct, prob, ids, inner=inner, failed=failed)
    return orient(repair_components(ct, prob, ids, fields, inner=inner, failed=failed))
