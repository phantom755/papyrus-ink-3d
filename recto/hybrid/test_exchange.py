"""MIT. Exhaustive small planners and sampled output comparisons with the v2 runner."""
from collections import Counter
from itertools import product
from threading import get_ident
import unittest

import numpy as np
import torch

import exchange
from layout import layout, choose
from plan import blocks, direction
from test_buffers import Source, Sink, reader, AXIS
from volume import stream as reference


def full_result(a, bounds, m):
    sink = Sink(bounds, m)
    reference(Source(a), sink, reader, AXIS, bounds, batch=3, m=m, log=0)
    assert sink.keys == sink.written.keys()
    return sink.written


def expected(raw, bounds, m, plan, done):
    # Enumerate adjacent cubes of each unfinished output independently.
    # A crop can be repeated in distinct lateral groups.
    zz, yy, xx = blocks(bounds, m)
    planned = set()
    for z, y, x in set(product(zz, yy, xx)) - set(done):
        for a, b, c in product((0, 1), repeat=3):
            planned.add(((y-yy.start)//plan.rows, (x-xx.start)//plan.columns, z-a, y-b, x-c))
    padded = np.pad(raw, (m, 2*m))
    calls = []
    for _, _, z, y, x in sorted(planned):
        box = tuple(slice(m*(k+1), m*(k+3)) for k in (z, y, x))
        q = padded[box]
        if np.count_nonzero(q) >= .05 * q.size:
            calls.append((q.tobytes(), direction(AXIS, (z, y, x), m).tobytes()))
    return len(planned), calls


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_optimizer(self):
        rng = np.random.default_rng(839)
        m = 4
        for _ in range(1000):
            shape = tuple(int(k) for k in rng.integers((1, 1, 1), (15, 17, 17)))
            gpu, cpu = int(rng.integers(1, 90))*8*m**3, int(rng.integers(1, 160))*8*m**3
            candidates = []
            for h, w, stage in product(range(1, shape[1]+1), range(1, shape[2]+1), (True, False)):
                p = layout(shape, h, w, m, stage)
                if p.host_bytes <= cpu and p.overlap_bytes <= gpu:
                    candidates.append(p)
            if not candidates:
                with self.assertRaises(ValueError):
                    choose(shape, gpu, cpu, m)
                continue
            target = min(candidates, key=lambda x: (x.calls, x.reads, x.stage, x.host_bytes,
                                                     x.overlap_bytes, x.rows, x.columns))
            self.assertEqual(choose(shape, gpu, cpu, m), target)

    def run_once(self, a, bounds, m, plan, prior, threaded):
        src, dst = Source(a), Sink(bounds, m, prior)
        calls = []

        def predict(raw, axis):
            calls.append((raw.tobytes(), axis.tobytes()))
            return reader(raw, axis)

        r = exchange.stream(src, dst, predict, AXIS, bounds, plan, m=m, log=0, prefetch=threaded)
        size, want = expected(a, bounds, m, plan, prior)
        self.assertEqual((r["tiles"], r["evaluated"], r["empty"]), (size, len(calls), size-len(calls)))
        self.assertLessEqual(r["peak_device_pairs"], plan.device_pairs)
        self.assertLessEqual(r["peak_host_pairs"], plan.host_pairs)
        self.assertEqual(r["staged_pairs"], r["restored_pairs"])
        self.assertEqual(r["staged_pairs"], len(dst.order) if plan.stage else 0)
        self.assertEqual(r["output_blocks"], len(dst.keys)-len(prior))
        self.assertEqual(r["sum_transfer_bytes"], 2*plan.pair_bytes*r["staged_pairs"])
        self.assertLessEqual(len(src.threads), 1)
        if src.reads:
            self.assertEqual(get_ident() not in src.threads, threaded)
        if not prior:
            self.assertEqual(r["tiles"], plan.calls)
        if len(dst.keys) == len(prior):
            self.assertFalse(calls or src.reads or dst.order)
        self.assertEqual(Counter(calls), Counter(want))
        self.assertTrue(calls == want)
        return dst.written

    def test_coverage(self):
        m = 4
        rng = np.random.default_rng(3483)
        count = 0
        for shape in [(1, 1, 1), (32, 5, 9), (7, 9, 19), (10, 35, 1), (2, 21, 18),
                      (22, 11, 8), (13, 22, 25), (14, 25, 13), (17, 17, 17), (8, 11, 27)]:
            raw = rng.integers(0, 255, size=shape, dtype=np.uint8)
            raw[0:8, :12, 0:9] = 0
            if shape == (22, 11, 8):
                raw[:] = 0
            for corners in [tuple((0, k) for k in shape), tuple((k//5, k-k//8) for k in shape)]:
                block_shape = tuple(map(len, blocks(corners, m)))
                original = full_result(raw, corners, m)
                missing = {k: v for k, v in original.items() if rng.random() < .47}
                for h, w in [(1, 1), (5, 2), (3, 6), (40, 40)]:
                    for stage, threaded in product((True, False), repeat=2):
                        p = layout(block_shape, min(block_shape[1], h), min(block_shape[2], w), m, stage)
                        for prior in ({}, missing, original):
                            self.assertEqual(self.run_once(raw, corners, m, p, prior, threaded), original)
                            count += 1
        self.assertEqual(count, 960)

    def test_interruption(self):
        m, shape = 4, (29, 19, 28)
        raw = np.random.default_rng(523).integers(1, 256, size=shape, dtype=np.uint8)
        bounds = tuple((0, a) for a in shape)
        dims = tuple(map(len, blocks(bounds, m)))
        plan = layout(dims, 5, 4, m, True)
        restart = layout(dims, 2, 7, m, False)
        original = full_result(raw, bounds, m)
        for count in [1, 2, 5, 7, 10]:
            dst = Sink(bounds, m)
            with self.assertRaisesRegex(IOError, "input interrupted"):
                exchange.stream(Source(raw, fail=count), dst, reader, AXIS, bounds,
                                plan, m=m, log=0, prefetch=True)
            self.assertEqual(self.run_once(raw, bounds, m, restart, dst.written, False), original)
        for after in [1, 8, 18, 34, 55]:
            dst = Sink(bounds, m)
            with self.assertRaises(InterruptedError):
                exchange.stream(Source(raw), dst, reader, AXIS, bounds, plan, m=m, log=0,
                                interrupt=lambda: len(dst.order) >= after)
            self.assertEqual(self.run_once(raw, bounds, m, restart, dst.written, True), original)

    def test_invalid(self):
        for a in [(0, 3, 4), (5, -1, 4), (2, 5), (2, 0.1, 5)]:
            with self.assertRaises(ValueError):
                choose(a, 4096, 8192, 4)
        with self.assertRaises(ValueError):
            choose((4, 1, 1), 1, 102400, 4)
        with self.assertRaises(ValueError):
            choose((4, 1, 1), 102400, 1, 4)
        raw = np.ones((8,)*3, dtype="u1")
        bounds = ((0, 8),)*3
        plan = layout((2, 2, 2), 2, 2, 4, True)
        with self.assertRaises(ValueError):
            exchange.stream(Source(raw), Sink(bounds, 4), reader, AXIS, bounds, plan, m=3, log=0)
        with self.assertRaises(ArithmeticError):
            exchange.stream(Source(raw), Sink(bounds, 4),
                            lambda x, a: (torch.full(x.shape, torch.nan), torch.ones(x.shape)),
                            AXIS, bounds, plan, m=4, log=0)


if __name__ == "__main__":
    unittest.main()
