"""Score a regular prediction at labelled surface points using trilinear interpolation.

PHerc. 0841 evaluation protocol from DeepakEz (ScrollPrize/villa PR 2877).
The published half-resolution convention is from Yupeng Tang's comparison:
https://github.com/yupengtang/vesuvius-3d-ink/tree/ed4f05e5336252f7810efc821ca03fab2d207175/benchmark
All inputs and outputs of these functions are in Z,Y,X axis order. Coordinates
are voxel centres. These functions evaluate finished predictions only.
"""
from itertools import product

import numpy as np

CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=np.int32)
STEPS = np.arange(-4, 5, dtype=np.float64)


def query(positions, normals, reduction=1):
    """Return distinct integer sample sites, corner indices and interpolation weights.

    reduction=2 corresponds to the average of 2x2x2 cells stored on a grid whose
    first location is (0.5, 0.5, 0.5) on the full grid. No per-reader offsets.
    """
    p = np.asarray(positions, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or n.shape != p.shape:
        raise ValueError("expected site-by-three arrays")
    if reduction not in (1, 2):
        raise ValueError("only the native or two-fold grid is defined")
    if not (np.isfinite(p).all() and np.isfinite(n).all()):
        raise ValueError("nonfinite coordinate or normal")
    if not np.allclose((n*n).sum(-1), 1., atol=2e-5):
        raise ValueError("unit normals required")
    q = (p[:, None] + STEPS[None, :, None] * n[:, None] - .5*(reduction - 1)) / reduction
    if not ((q >= 0).all() and (q < 65534).all()):
        raise ValueError("outside the supported coordinate domain")
    base = np.floor(q).astype(np.int32)
    delta = q - base
    weights = np.ones((*q.shape[:2], 8), dtype=np.float64)
    codes = np.zeros(weights.shape, dtype=np.uint64)
    for axis, shift in enumerate((32, 16, 0)):
        upper = CORNERS[:,axis]
        part = delta[...,axis,None]
        weights *= np.where(upper, part, 1.-part)
        codes |= (base[...,axis,None] + upper).astype(np.uint64) << shift
    uq, inv = np.unique(codes.reshape(-1), return_inverse=True)
    grid = np.stack([(uq >> shift) & 65535 for shift in (32, 16, 0)], -1).astype(np.int32)
    return grid, inv.reshape(weights.shape).astype(np.int32), weights


def sample(values, index, weights):
    a = np.asarray(values)
    if a.ndim != 1 or index.shape != weights.shape or index.shape[-1] != 8:
        raise ValueError("invalid look-up shape")
    if index.min() < 0 or index.max() >= a.size:
        raise ValueError("out of bounds")
    if not np.isfinite(a).all() or not np.allclose(weights.sum(-1), 1.):
        raise ValueError("invalid sampled values or weights")
    return (a[index]*weights).sum(-1).astype(np.float32)


def auc(y, x):
    """Count positive/negative pairs, splitting ties evenly."""
    y, x = np.asarray(y), np.asarray(x)
    if y.ndim != 1 or y.shape != x.shape or not np.isfinite(x).all():
        raise ValueError("a finite vector per label is required")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("binary labels only")
    neg = np.sort(x[y == 0])
    pos = x[y == 1]
    if not (len(neg) and len(pos)):
        raise ValueError("both labels are required")
    low = np.searchsorted(neg, pos, side='left')
    high = np.searchsorted(neg, pos, side='right')
    return float((low+high).mean()/(2*len(neg)))


def evaluate(labels, offsets, groups):
    """Compute a region mean, never a pooled score. Missing surface sites are errors."""
    z = np.asarray(offsets)
    y, groups = np.asarray(labels), np.asarray(groups)
    if z.shape != (len(y), 9) or y.shape != groups.shape:
        raise ValueError("one labelled group per nine-point profile is required")
    if not np.isfinite(z).all():
        raise ValueError("do not silently disqualify difficult sites")
    metrics = {'at_point': z[:,4], 'band_max': z.max(1),
               'mean2': z[:,2:7].mean(1), 'mean3': z[:,1:8].mean(1)}
    rows = []
    for group in np.unique(groups):
        ok = groups == group
        rows.append(dict(region=str(group), points=int(ok.sum()), positives=int(y[ok].sum()),
                         **{name: auc(y[ok], v[ok]) for name, v in metrics.items()},
                         per_offset=[auc(y[ok], v[ok]) for v in z.T]))
    return {'points': len(y), 'by_region': rows,
            'mean_of_regions': {k: float(np.mean([r[k] for r in rows])) for k in metrics}}


def test():
    rng = np.random.default_rng(211)
    r = rng.standard_normal((45, 57, 32)).astype(np.float32)
    sites = rng.uniform([7, 9, 10], [33, 43, 21], (128, 3))
    direction = rng.standard_normal(sites.shape)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    for reduction in (1, 2):
        grid, ix, w = query(sites, direction, reduction)
        data = r[tuple(grid.T)]
        got = sample(data, ix, w)
        check, inv, wt = query(sites, -direction, reduction)
        np.testing.assert_array_equal(grid, check)
        np.testing.assert_allclose(got, sample(data, inv, wt)[:,::-1])
        coeff = np.array([.7, -.3, 1.5])
        oracle = ((sites[:,None]+direction[:,None]*STEPS[None,:,None]-.5*(reduction-1))/reduction) @ coeff
        np.testing.assert_allclose(sample(grid@coeff, ix, w), oracle, atol=5e-6)
        try:
            from scipy.ndimage import map_coordinates
        except ImportError:
            continue
        xyz = (sites[:,None]+direction[:,None]*STEPS[None,:,None]-.5*(reduction-1))/reduction
        independent = map_coordinates(r, np.moveaxis(xyz, -1, 0), order=1)
        np.testing.assert_allclose(got, independent, atol=1e-6)
    assert auc([1,0,1,0],[3,3,2,0]) == .625
    labels = np.arange(128) % 2
    results = evaluate(labels, np.repeat(labels[:,None], 9, 1), np.arange(128)//32)
    assert results['points'] == 128 and set(results['mean_of_regions'].values()) == {1.}
    print("Verified both grids, normal reversal, linear fields, ties and equal region weighting")


if __name__ == '__main__':
    test()
