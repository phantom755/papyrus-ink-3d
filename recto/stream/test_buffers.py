"""MIT. Exercise the volume schedule without downloading weights or a CT."""
from itertools import product
from threading import get_ident, Event
import numpy as np
import torch
from buffers import stream, live_blocks
from plan import blocks


class Source:
    def __init__(self, raw, fail=None):
        self.raw = raw
        self.shape, self.dtype = raw.shape, raw.dtype
        self.reads = []
        self.threads = set()
        self.fail = fail
        self.third = Event()

    def __getitem__(self, slices):
        self.threads.add(get_ident())
        self.reads.append(tuple((s.start, s.stop) for s in slices))
        if len(self.reads) == self.fail:
            raise IOError('input interrupted')
        if len(self.reads) == 3:
            self.third.set()
        return self.raw[slices]


class Sink:
    def __init__(self, bounds, m, previous=None):
        self.keys = set(product(*blocks(bounds, m)))
        self.written = {} if previous is None else dict(previous)
        self.order = []

    def done(self, k):
        assert k in self.keys
        return k in self.written

    def put(self, k, sl, values):
        assert k in self.keys and k not in self.written
        assert values.shape == tuple(s.stop-s.start for s in sl)
        self.written[k] = (sl, values.tobytes())
        self.order.append(k)

    def flush(self):
        pass


def reader(raw, axis):
    x = torch.as_tensor(raw, dtype=torch.float32)
    weight = (.25 + .5 * (x > 0).float())
    ink = (x / 380 + .09 * float(axis[1]) + .12).clamp(0, 1) * weight
    return ink, weight


AXIS = np.array([[0., .1, 10.], [20., 8., 17.], [200., 24., 32.]])


def example(raw, bounds, m, size, threaded, previous=None):
    src = Source(raw)
    dst = Sink(bounds, m, previous)
    calls = []

    def model(x, axis):
        calls.append((x.tobytes(), axis.tobytes()))
        return reader(x, axis)

    r = stream(src, dst, model, AXIS, bounds, size, m, log=0, prefetch=threaded)
    z, h, w = map(len, blocks(bounds, m))
    assert r['peak_overlap_blocks'] <= live_blocks(min(size, h), min(size, w))
    assert r['peak_overlap_bytes'] == 8 * m**3 * r['peak_overlap_blocks']
    assert set(dst.written) == dst.keys
    assert r['evaluated'] == len(calls) == r['tiles']-r['empty']
    assert r['output_blocks'] == len(dst.order) == len(dst.keys)-len(previous or {})
    assert len(src.threads) <= 1
    if src.reads:
        assert (get_ident() not in src.threads) == threaded
    if not dst.order:
        assert not src.reads and not calls and not r['peak_overlap_blocks']
    return dst.written, dst.order, src.reads, calls


def tests():
    rng = np.random.default_rng(631)
    m = 4
    count = 0
    for shape in [(2, 3, 1), (33, 4, 19), (18, 31, 2), (7, 18, 21), (24, 23, 17), (17, 69, 41)]:
        raw = rng.integers(0, 255, size=shape, dtype='u1')
        raw[:8, :11, :13] = 0
        bounds = tuple((0, a) for a in shape)
        roi = tuple((int(a*.1), max(1, int(a*.89))) for a in shape)
        for corners in [bounds, roi]:
            full = example(raw, corners, m, 6, False)[0]
            for size in [1, 3, 5, 24]:
                old = {k: val for k, val in full.items() if rng.uniform() < .63}
                for partial in [None, old, full]:
                    a = example(raw, corners, m, size, False, partial)
                    b = example(raw, corners, m, size, True, partial)
                    assert a == b and a[0] == full
                    count += 2

    raw = np.full((40, 10, 12), 88, dtype='u1')
    bounds = tuple((0, n) for n in raw.shape)
    ref = example(raw, bounds, m, 5, False)[0]
    for fail in [1, 2, 3, 5, 10]:
        dst = Sink(bounds, m)
        try:
            stream(Source(raw, fail), dst, reader, AXIS, bounds, 5, m, log=0, prefetch=True)
        except IOError as exc:
            assert str(exc) == 'input interrupted'
        else:
            raise AssertionError('hidden read failure')
        assert example(raw, bounds, m, 3, True, dst.written)[0] == ref

    # The third actual slab read must happen while the second crop plane
    # is being evaluated. The first input slab is outside the volume.
    in_reader = Event()
    read_started = Event()

    class OverlapSource(Source):
        def __getitem__(self, key):
            if len(self.reads) == 2:
                read_started.set()
                if not in_reader.wait(10):
                    raise AssertionError('no inference during acquisition')
            return super().__getitem__(key)

    src = OverlapSource(raw)
    dst = Sink(bounds, m)
    evaluated = 0

    def concurrent(x, axis):
        nonlocal evaluated
        evaluated += 1
        if evaluated == 17:  # Four by four contributing crops per plane.
            in_reader.set()
            if not read_started.wait(10):
                raise AssertionError('no concurrent input acquisition')
        return reader(x, axis)

    stream(src, dst, concurrent, AXIS, bounds, 5, m, log=0, prefetch=True)
    assert read_started.is_set() and in_reader.is_set() and dst.written == ref
    print(count, 'schedules, nonuniform resume, acquisition errors and prefetch OK')


if __name__ == '__main__':
    torch.set_num_threads(1)
    tests()
