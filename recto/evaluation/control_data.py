"""Prepare the PHerc. 846B and 1451 public controls from the original labels.

Keep labels, positions and scores out of the inference function. These files
are only needed for optional verification after freezing the detector.
"""

from pathlib import Path
import contextlib
import csv
from functools import lru_cache
from itertools import product
import json
import os
import tempfile
import zipfile

import numpy as np
import requests
from scipy import ndimage
from scipy.spatial import cKDTree
import tifffile

import development as dev

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "controls.json").read_text())
OFFSETS = np.arange(-6, 7, dtype=np.float32)


def check(path, meta):
    if path.stat().st_size != meta["size"] or dev.sha256(path) != meta["sha"]:
        raise ValueError(f"Reference mismatch for {path.name}")


def acquire(path, meta, fetch):
    if path.exists():
        check(path, meta)
        return
    if not fetch:
        raise FileNotFoundError(f"Missing {path}. Use --fetch-references to download.")
    path.parent.mkdir(exist_ok=True, parents=True)
    with requests.get(meta["url"], stream=True, timeout=(20, 100)) as reply:
        reply.raise_for_status()
        commit(path, meta, reply.iter_content(2**20))


def commit(path, meta, chunks):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / "download"
        with temp.open("xb") as f:
            for b in chunks:
                if f.tell() + len(b) > meta["size"]:
                    raise ValueError("Reference larger than expected")
                f.write(b)
        check(temp, meta)
        os.replace(temp, path)


def verify_arrays(t, points, target, region):
    info = MANIFEST[t]
    for k, x in (("sites", points), ("target", target), ("groups", region)):
        if dev.digest(x) != info[k]:
            raise RuntimeError(f"{t} {k} mismatch. Check reference inputs and dependency versions.")
    if (
        points.dtype != np.int16
        or target.dtype != bool
        or not (points.max(0) < np.array(info["shape"]) - 128).all()
    ):
        raise ValueError("Unexpected site or target format")
    print(t, len(target), "labels", len(points), "distinct voxels", flush=True)


def hand(refs, axis_path, fetch):
    """Keep locations sampled on the fixed z11 grid away from every fitting box."""
    t = "0846B"
    file = refs / "z11-points.npz"
    acquire(file, MANIFEST[t]["reference"], fetch)
    with (dev.RECTO / "training" / "locations.csv").open(encoding="utf8") as f:
        loc = np.array(
            [[int(r[k]) for k in "zyx"] for r in csv.DictReader(f) if r["scroll"] == "PHerc0846B"]
        )
    if loc.shape != (504, 3):
        raise ValueError("Expected 504 original geometry candidates")
    tree = cKDTree(loc)
    with np.load(file, allow_pickle=False) as raw:
        y, x = raw["picture_yx"].T
        ii = np.flatnonzero((y % 5 == 2) & (x % 5 == 2))
        xyz = raw["zyx"]
        ii = ii[tree.query(xyz[ii], p=np.inf, workers=1)[0] > 320]
        q = xyz[ii].astype("f")
        n = raw["normal_zyx"][ii].astype("f")
        target = raw["label"][ii].astype(bool)
        region = raw["half"][ii]
    ctl = json.loads(axis_path.read_text())["control_points"]
    a, b, c = np.array([[r[k] for k in "zyx"] for r in ctl]).T
    z, y, x = q.T
    v = np.stack((0 * z, y - np.interp(z, a, b), x - np.interp(z, a, c)), 1)
    radial = np.sum(n * v, 1) / np.linalg.norm(v, axis=1).clip(1.0e-5)
    n[radial < 0] *= -1
    xyz = np.rint(q[:, None] + n[:, None] * OFFSETS[None, :, None]).astype("<i2")
    points, back = np.unique(xyz.reshape(-1, 3), axis=0, return_inverse=True)
    rays = back.reshape(-1, 13).astype(np.int32)
    verify_arrays(t, points, target, region)
    keys = np.unique(points // 128, axis=0).astype(int)
    tiles = np.unique((keys[:, None] - np.array(dev.OFFSETS)[None]).reshape(-1, 3), axis=0)
    sep = tree.query(tiles * 128 + 127.5, p=np.inf, workers=1)[0]
    if sep.min() <= 184:
        raise ValueError("Overlapping test and training crops")
    return (
        points,
        target,
        region,
        ("left", "right", "margin"),
        lambda values: values[rays],
        np.ones(len(target), bool),
    )


class Plane:
    def __init__(self, name):
        self.file = tifffile.TiffFile(name)
        self.pg = p = self.file.pages[0]
        self.shape = p.shape
        self.dtype = p.dtype
        self.fd = self.file.filehandle
        if (
            len(self.shape) != 2
            or p.samplesperpixel != 1
            or p.dtype not in (np.uint8, np.float32, np.float64)
        ):
            raise ValueError("expected a single band")
        self.th = int(p.tilelength if p.is_tiled else p.rowsperstrip)
        self.tw = int(p.tilewidth if p.is_tiled else p.imagewidth)
        if self.th * self.tw * self.dtype.itemsize > 500 * 2**20:
            raise ValueError("large segment")
        self.ny = (self.shape[0] + self.th - 1) // self.th
        self.nx = (self.shape[1] + self.tw - 1) // self.tw
        if self.nx * self.ny != len(p.dataoffsets):
            raise ValueError("unexpected tiles")
        self.reader = lru_cache(
            maxsize=max(1, min(128, 60000000 // (self.th * self.tw * self.dtype.itemsize)))
        )(self.tile)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.reader.cache_clear()
        self.file.close()

    def tile(self, i, j):
        n = i * self.nx + j
        p = self.pg
        off = p.dataoffsets[n]
        size = p.databytecounts[n]
        if off == 0 or size == 0:
            if self.dtype != np.uint8:
                raise ValueError("missing coordinate tile")
            return np.zeros((self.th, self.tw), self.dtype)
        if size > 500 * 2**20:
            raise ValueError("unusually large byte count")
        self.fd.seek(off)
        block = self.fd.read(size)
        if len(block) != size:
            raise OSError("short TIFF read")
        a, where, shape = p.decode(block, n)
        assert where[2:4] == (i * self.th, j * self.tw)
        assert a.ndim == 4 and a.shape[0] == a.shape[-1] == 1 and a.dtype == self.dtype
        return a[0, :, :, 0]

    def rect(self, y0, x0, y1, x1):
        if not (0 <= y0 < y1 <= self.shape[0] and 0 <= x0 < x1 <= self.shape[1]):
            raise IndexError("invalid box")
        if (y1 - y0) * (x1 - x0) > 5_000_000:
            raise ValueError("box too large")
        out = np.empty((y1 - y0, x1 - x0), self.dtype)
        for i in range(y0 // self.th, (y1 - 1) // self.th + 1):
            for j in range(x0 // self.tw, (x1 - 1) // self.tw + 1):
                tile = self.reader(i, j)
                a = i * self.th
                b = j * self.tw
                u = max(a, y0)
                v = max(b, x0)
                e = min(a + self.th, y1)
                f = min(b + self.tw, x1)
                out[u - y0 : e - y0, v - x0 : f - x0] = tile[u - a : e - a, v - b : f - b]
        return out


def load_patch(planes, box):
    """Derive labelled points from cells that have four valid, consistent CT corners."""
    x, y, r, b = (int(n) for n in box)
    gy, gx = planes["z"].shape
    margin = 16
    i = max(0, y // 4 - margin)
    j = max(0, x // 4 - margin)
    h = min(gy, (b + 3) // 4 + margin)
    w = min(gx, (r + 3) // 4 + margin)
    assert y >= 0 and x >= 0 and y < b <= planes["ok"].shape[0] and x < r <= planes["ok"].shape[1]
    v = np.stack([planes[k].rect(i, j, h, w) for k in "zyx"], axis=-1).astype("f")
    legal = np.isfinite(v).all(-1) & (v > 0).all(-1)
    zlen, xlen = [np.linalg.norm(np.diff(v, axis=a), axis=-1) for a in [0, 1]]
    valid = legal[:-1, :-1] & legal[1:, :-1] & legal[:-1, 1:] & legal[1:, 1:]
    valid &= (zlen[:, :-1] < 12) & (zlen[:, 1:] < 12) & (xlen[:-1, :] < 12) & (xlen[1:, :] < 12)
    # A complete box defines supervised pixels. Ignore unknown portions of that box.
    known = planes["ok"].rect(y, x, b, r)[::2, ::2] > 0
    ink = planes["ink"].rect(y, x, b, r)[::2, ::2] > 0
    a, c = np.where(known)
    rc = np.stack([y + 2 * a, x + 2 * c], axis=-1)
    uv = rc - [4 * i, 4 * j]
    use = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < 4 * (h - i - 1)) & (uv[:, 1] < 4 * (w - j - 1))
    use[use] = valid[tuple((uv[use] // 4).T)]
    labels = ink[a[use], c[use]]
    # Bilinear reconstruction, at four pixels per node. Estimate normals over
    # small neighborhoods as in the Tang reference. At holes a zero normal means
    # that only the central plane is measurable.
    yy, xx = np.mgrid[: 4 * (v.shape[0] - 1), : 4 * (v.shape[1] - 1)]
    coord = np.array([yy, xx], dtype="f") * 0.25
    full = np.stack(
        [ndimage.map_coordinates(v[..., d], coord, order=1, prefilter=False) for d in range(3)], -1
    )
    ok = np.repeat(np.repeat(valid, 4, axis=0), 4, axis=1)
    er = ndimage.minimum_filter(ok, size=25, mode="constant", cval=0)

    def span(axis):
        return np.roll(full, -8, axis) - np.roll(full, 8, axis)

    n = np.cross(span(0), span(1))
    length = np.linalg.norm(n, axis=2, keepdims=True)
    n *= er[..., None] / np.maximum(length, 1.0e-6)
    n = ndimage.uniform_filter(n, size=(33, 33, 1), mode="constant")
    ij = tuple(uv[use].T)
    normal = n[ij]
    scale = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.where(scale > 1.0e-6, normal / np.maximum(scale, 1.0e-6), 0.0)
    return (
        full[ij],
        normal,
        labels,
        rc[use],
        dict(known=int(known.sum()), remaining=len(labels), no_normal=int((scale <= 1.0e-6).sum())),
    )


def pack(x):
    u = x.astype("i8")
    return (u[..., 0] * 32768 + u[..., 1]) * 32768 + u[..., 2]


def decode(code):
    return np.stack((code // 1073741824, (code // 32768) % 32768, code % 32768), -1).astype("i2")


def sample(q, n):
    return q[:, None] + OFFSETS[None, :, None] * n[:, None]


def lattice(q, n):
    base = np.floor(sample(q, n)).astype("i")
    u = np.unique(pack(base))
    # Keep a sparse integer grid, and sample it trilinearly after all overlap
    # blending is finished. No interpolation of the target, no interpolation
    # between model inputs and no leak of labels to the renderer.
    index = np.unique(np.concatenate([u + pack(np.array(v)) for v in product((0, 1), repeat=3)]))
    return decode(index)


def sample_scores(xyz, values, q, n):
    assert xyz.dtype == np.int16 and xyz.shape == (len(values), 3)
    idx = pack(xyz)
    assert (np.diff(idx) > 0).all()
    out = np.empty((len(q), len(OFFSETS)), "f")
    for step in range(0, len(q), 8000):
        sl = slice(step, step + 8000)
        p = sample(q[sl], n[sl])
        base = np.floor(p).astype("i")
        part = p - base.astype("f")
        z = np.zeros(p.shape[:2], "f")
        for delta in product((0, 1), repeat=3):
            d = np.array(delta)
            k = pack(base + d)
            j = np.searchsorted(idx, k)
            assert (idx[j] == k).all()
            w = np.prod(np.where(d, part, 1.0 - part), -1)
            z += values[j] * w
        out[sl] = z
    return out


def planes(refs, fetch):
    meta = MANIFEST["1451"]
    archive = refs / "test.zip"
    files = meta["files"]
    root = refs / "planes"
    paths = {k: root / (k + Path(row["name"]).suffix) for k, row in files.items()}
    if not all(p.exists() for p in paths.values()):
        acquire(archive, meta["reference"], fetch)
        root.mkdir(exist_ok=True, parents=True)
        with zipfile.ZipFile(archive) as z:
            for k, p in paths.items():
                if p.exists():
                    continue
                row = files[k]
                item = z.getinfo(row["name"])
                if item.file_size != row["size"]:
                    raise ValueError("Unexpected archive member size")
                with z.open(item) as src:
                    commit(p, row, iter(lambda: src.read(4 * 2**20), b""))
    for k, p in paths.items():
        check(p, files[k])
    return paths


def letters(refs, axis_path, fetch):
    """Use all eleven complete character boxes and both classes within each box."""
    t = "1451"
    files = planes(refs, fetch)
    meta = json.loads(files["meta"].read_text())
    if meta["scale"] != [0.25, 0.25] or meta["scroll"] != "PHerc1451" or meta["format"] != "tifxyz":
        raise ValueError("Unexpected surface")
    if (
        meta["volume"].rstrip("/").split("/", 3)[-1]
        != json.loads(axis_path.read_text())["volume"].split("/", 3)[-1]
    ):
        raise ValueError("Different source scan")
    boxes = [b for b in json.loads(files["boxes"].read_text())["boxes"] if b["cls"] == "char"]
    if len(boxes) != 11 or any(b["src"] != "painted" for b in boxes):
        raise ValueError("Unexpected letter series")
    arrays = []
    names = []
    points = []
    with contextlib.ExitStack() as cm:
        ps = {k: cm.enter_context(Plane(files[k])) for k in ("x", "y", "z", "ok", "ink")}
        for key in np.random.default_rng(0).permutation(len(boxes)):
            b = boxes[key]
            q, n, y, _, _ = load_patch(ps, b["strip_box"])
            if min(y.sum(), (~y).sum()) < 200 or len(y) > 200000:
                raise ValueError("Unexpected label counts")
            arrays.append((q, n, y, np.full(len(y), len(names), np.int16)))
            names.append(str(b["id"]))
            points.append(lattice(q, n))
    q, n, target, region = map(np.concatenate, zip(*arrays))
    xyz = decode(np.unique(np.concatenate([pack(p) for p in points])))
    verify_arrays(t, xyz, target, region)
    valid = np.linalg.norm(n, axis=1) >= 1.0e-6
    if int((~valid).sum()) != 410:
        raise ValueError("Normal quality differs from the reference")
    return xyz, target, region, names, lambda values: sample_scores(xyz, values, q, n), valid
