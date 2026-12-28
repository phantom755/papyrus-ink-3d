"""MIT. Check schedule arithmetic without a GPU, network, NumPy or PyTorch."""
from itertools import product
import unittest

from estimate import catalogue, estimates
from layout import choose, layout, sizes


MIB = 2**20


def stripes(length, step):
    for start in range(0, length, step):
        yield min(step, length - start)


class Schedule(unittest.TestCase):
    def test_counts(self):
        # Compute costs by walking actual regions, including the final short group.
        for stage, expected in [(True, 3415095), (False, 3960277)]:
            inputs = list(catalogue())
            rows = list(estimates(1024, 8192, allow_staging=stage))
            self.assertEqual(len(rows), 13)
            self.assertEqual(len(inputs), len(rows))
            for (scroll, shape, start), row in zip(inputs, rows):
                self.assertEqual(scroll, row["scroll"])
                z, y, x = (1 + (n-1)//128 for n in shape)
                z -= start//128
                self.assertEqual(row["distinct"], (z+1)*(y+1)*(x+1))
                self.assertLessEqual(row["overlap_bytes"], 1024*MIB)
                self.assertLessEqual(row["host_tile_and_sum_bytes"], 8192*MIB)
                self.assertEqual(row["stage"], stage)
                self.assertEqual(row["sum_transfer_bytes_if_fresh"], int(stage)*32*MIB*z*y*x)
                for key, h, w, pad in [("standard_6", 6, 6, 1), ("stream_12", 12, 12, 1),
                                       ("calls", row["rows"], row["columns"], 1),
                                       ("reads", row["rows"], row["columns"], 2)]:
                    total = sum((z+pad)*(ny+pad)*(nx+pad)
                                for ny, nx in product(stripes(y, h), stripes(x, w)))
                    self.assertEqual(total, row[key])
            self.assertEqual([sum(r[k] for r in rows) for k in
                              ("distinct", "standard_6", "stream_12", "calls")],
                             [3122805, 4143947, 3603566, expected])

    def test_budget(self):
        for shape, gpu, ram in [((1, 1, 1), 16, 72), ((2, 1, 1), 32, 72)]:
            plan = choose(shape, gpu*MIB, ram*MIB)
            self.assertEqual((plan.overlap_bytes, plan.host_bytes), (gpu*MIB, ram*MIB))
            self.assertFalse(plan.stage)
            with self.assertRaises(ValueError):
                choose(shape, gpu*MIB-1, ram*MIB)
            with self.assertRaises(ValueError):
                choose(shape, gpu*MIB, ram*MIB-1)
        for overlap, host in [(0, 128), (512, -2), (1.5, 1024)]:
            with self.assertRaises(ValueError):
                list(estimates(overlap, host))

    def test_breakpoints(self):
        for n in (1, 2, 3, 4, 37, 163, 1024, 12347):
            distinct = {}
            for k in range(1, n+1):
                distinct.setdefault((n+k-1)//k, k)
            self.assertEqual(list(sizes(n)), list(distinct.values()))

    def test_long_strips(self):
        for dims in ((1, 3, 113), (21, 103, 1), (15, 1, 1061), (5, 207, 5)):
            for gpu, host, staging in product((64, 192, 1024), (128, 4096), (False, True)):
                plans = (layout(dims, h, w, 128, stage)
                         for h, w, stage in product(range(1, dims[1]+1), range(1, dims[2]+1),
                                                   (False, True) if staging else (False,)))
                feasible = (x for x in plans if x.overlap_bytes <= gpu*MIB and x.host_bytes <= host*MIB)
                optimum = min(feasible, key=lambda x: (x.calls, x.reads, x.stage, x.host_bytes,
                                                       x.overlap_bytes, x.rows, x.columns))
                self.assertEqual(choose(dims, gpu*MIB, host*MIB, allow_staging=staging), optimum)


if __name__ == "__main__":
    unittest.main()
