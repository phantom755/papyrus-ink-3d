"""Independent phantoms exercise sheet separation, normals and coordinates."""

import unittest

import numpy as np

from papyrus_ink import geometry as geo


class TestGeometry(unittest.TestCase):
    def test_no_seed(self):
        p = np.full((17, 19, 23), 0.55, np.float32)
        self.assertFalse(geo.seedgroups(p).any())
        self.assertEqual(geo.charts(np.zeros_like(p, dtype=np.uint8), p), [])

    def test_face_growth_separate_seeds_and_deterministic_tie(self):
        p = np.zeros((7, 9, 17), np.float32)
        p[:, :, 2:15] = 0.42
        p[:, :, [2, 14]] = 0.95
        p[0, 0, 0] = 0.99
        ids = geo.seedgroups(p, minseed=6, reach=5)
        self.assertEqual(ids[0, 0, 0], 0)
        self.assertTrue((ids[:, :, 2:8] == 1).all())
        self.assertTrue((ids[:, :, 8] == 0).all())
        self.assertTrue((ids[:, :, 9:15] == 2).all())
        expanded = geo.seedgroups(p, minseed=6, reach=6)
        self.assertTrue((expanded[:, :, 8] == 1).all())

    def test_separated_parallel_planes(self):
        p = np.zeros((72,) * 3, np.float32)
        p[:, :, 22:25] = 0.95
        p[:, :, 47:50] = 0.95
        ct = np.zeros_like(p, dtype=np.uint8) + 50
        ct[:, :, 24:33] = 124
        ct[:, :, 49:56] = 124
        fields = geo.charts(ct, p, inner=44)
        self.assertEqual(len(fields), 2)
        seen = np.zeros_like(p, dtype=np.uint8)
        for f, offset in zip(fields, (23, 48), strict=True):
            seen[tuple(f.pts.T)] += 1
            np.testing.assert_allclose(f.surface[..., 2], offset, atol=0.01)
            self.assertGreater(float(f.normal[..., 2].mean()), 0.99)
            a = f.render(ct, steps=[-4, 0, 4])
            self.assertAlmostEqual(float(a[2].mean() - a[0].mean()), 74, places=2)
        self.assertEqual(int(seen.max()), 1)
        self.assertEqual(int(seen.sum()), int((p > 0).sum()))

    def test_oblique_basis_is_right_handed(self):
        for v in [[1, 0, 0], [0, 1, 0], [-0.05, 0.9, 0.8], [-0.9, 0.4, 0.5]]:
            a = geo.eye(np.array(v, np.float32))
            np.testing.assert_allclose(a @ a.T, np.eye(3), atol=1.0e-6)
            self.assertAlmostEqual(float(np.linalg.det(a)), 1.0, places=6)

    def test_weak_bridge_between_parallel_sheets(self):
        p = np.zeros((72,) * 3, np.float32)
        p[:, :, 22:25] = 0.99
        p[:, :, 34:37] = 0.99
        # A thin bridge connects the sheets at the initial seed threshold.
        p[30:35, 32:35, 25:34] = 0.90
        ct = np.zeros(p.shape, dtype=np.uint8)
        ids = geo.seedgroups(p)
        self.assertEqual(ids.max(), 1)
        failed = set()
        initial = geo.components(ct, p, ids, inner=44, failed=failed)
        self.assertEqual(len(initial), 0)
        self.assertEqual(failed, {1})
        fields = geo.charts(ct, p, inner=44)
        self.assertEqual(len(fields), 2)
        used = np.zeros_like(p, dtype=np.uint8)
        for f, center in zip(fields, (23, 35), strict=True):
            good = f.pts[abs(f.resid) < 3]
            used[tuple(good.T)] += 1
            self.assertAlmostEqual(float(np.median(good[:, 2])), center, places=2)
        self.assertEqual(used.max(), 1)
        self.assertFalse(used[p == 0].any())
        self.assertGreater(used[p > 0.94].mean(), 0.99)

    def test_confident_join_with_no_second_seed_is_left_intact(self):
        p = np.zeros((72,) * 3, np.float32)
        p[:, :, 22:25] = 0.99
        p[:, :, 31:34] = 0.99
        p[30:35, 32:35, 25:31] = 0.99
        ct = np.zeros(p.shape, dtype=np.uint8)
        ids = geo.seedgroups(p)
        first = geo.components(ct, p, ids, inner=44)
        self.assertEqual(len(first), 1)
        result = geo.repair_components(ct, p, ids, first, inner=44)
        self.assertIs(result, first)
