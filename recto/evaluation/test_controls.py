"""Offline tests of the optional controls on a synthetic TIFF and a linear field."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import tifffile

from controls import metrics, results
from control_data import Plane, lattice, sample_scores, sample, commit, check
import development as dev


def test_sampling():
    rng = np.random.default_rng(2512)
    points = rng.uniform(200, 800, (12443, 3)).astype("f")
    normal = rng.normal(size=points.shape).astype("f")
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    normal[::11] = 0
    indices = lattice(points, normal)
    a = np.array([0.17, 0.06, 0.041], dtype="f")
    sampled = sample_scores(indices, indices.astype("f") @ a, points, normal)
    assert np.allclose(sampled, sample(points, normal) @ a, rtol=0, atol=8.0e-5)
    assert np.array_equal(sampled[::11].max(1), sampled[::11].min(1))


def test_windows():
    with TemporaryDirectory() as d:
        path = Path(d) / "samples.tif"
        rng = np.random.default_rng(2512)
        for config in (dict(tile=(48, 64)), dict(rowsperstrip=15)):
            for dt in [np.uint8, np.float32]:
                data = rng.integers(0, 240, size=(247, 265), dtype="u1").astype(dt)
                tifffile.imwrite(path, data, bigtiff=True, compression="deflate", **config)
                with Plane(path) as sf:
                    for box in (
                        (0, 0, 247, 265),
                        (20, 65, 145, 151),
                        (29, 1, 30, 2),
                        (246, 264, 247, 265),
                    ):
                        y, x, e, f = box
                        np.testing.assert_array_equal(sf.rect(*box), data[y:e, x:f])
        meta = dict(size=path.stat().st_size, sha=dev.sha256(path))
        saved = Path(d) / "second.tif"
        commit(saved, meta, [path.read_bytes()])
        check(saved, meta)
        try:
            commit(saved, meta, [b"bad data"])
        except ValueError:
            pass
        else:
            raise AssertionError("Bad reference was accepted")
        check(saved, meta)


def test_scoring():
    y = np.arange(24) % 3 == 0
    group = np.repeat([0, 1], 12)
    z = np.zeros((len(y), 13), "f")
    assert metrics(y, z)["thin_auc"] == 0.5
    assert metrics(y, z)["thin_ap"] == 1.0 / 3.0
    z[y & (group == 0), 6] = 0.6
    m = results(y, group, ["first", "second"], z)
    assert m["macro"]["thin_auc"] == 0.75
    assert m["groups"][0]["metrics"]["thin_ap"] == 1.0
    z[y & (group == 1), 3] = 1.0
    assert metrics(y, z)["wide_auc"] == 1.0
    assert metrics(y, z)["thin_auc"] == 0.75


if __name__ == "__main__":
    test_windows()
    test_sampling()
    test_scoring()
    print(
        "Control windows, file integrity, linear fields, missing normals and equal-score tests passed."
    )
