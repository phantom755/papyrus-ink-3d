"""MIT. Evaluate independent cubes and Gaussian-average on a fixed voxel grid.

Each output block sees the same contributors, in the same order, for any
group size, region request or resumed run. Recycle a block's storage as
soon as the final contribution has been made. No inference state is reused.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import itertools
import time

import numpy as np
import torch
import _runner  # load the companion runner before importing plan
from plan import blocks, section, groups, input_slab, make_tile, direction, gaussian, target_block


def live_blocks(height, width):
    # A plane, the next row, and up to two newly touched cells in the
    # following row before the current cell receives its last contribution.
    return min(2 * height * width, height * width + width + min(2, width))


class Buffers:
    """One pair of floating-point sums per unfinished block."""

    def __init__(self, limit, m, device):
        self.limit = limit
        self.shape = (2, m, m, m)
        self.device = device
        self.free = []
        self.allocated = 0
        self.live = 0
        self.peak = 0

    def acquire(self):
        if self.free:
            result = self.free.pop()
        else:
            if self.allocated >= self.limit:
                raise RuntimeError('overlap storage bound exceeded')
            result = torch.empty(self.shape, dtype=torch.float32, device=self.device)
            self.allocated += 1
        self.live += 1
        self.peak = max(self.peak, self.live)
        return result.zero_()

    def release(self, value):
        self.free.append(value)
        self.live -= 1


class Plane:
    def __init__(self, z, ys, xs, pool, sink):
        self.z = z
        self.todo = {(y, x) for y in ys for x in xs if not sink.done((z, y, x))}
        self.pool = pool
        self.active = {}

    def cell(self, y, x):
        k = y, x
        if k not in self.todo:
            return None
        if k not in self.active:
            self.active[k] = self.pool.acquire()
        return self.active[k]

    def write(self, y, x, bounds, m, sink):
        k = y, x
        if k not in self.todo:
            return 0
        pair = self.active.pop(k)
        ink, weight = pair
        key = self.z, y, x
        local, output = target_block(key, bounds, m)
        p = ink[local] / weight[local].clamp_min(.001)
        v = torch.round(p * 255.).clamp_(0., 255.).to(torch.uint8).contiguous().cpu().numpy()
        sink.put(key, output, v)
        self.todo.remove(k)
        self.pool.release(pair)
        return 1


def contributions(planes, y, x, m):
    for iz, plane in enumerate(planes):
        if plane is None or not plane.todo:
            continue
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            buf = plane.cell(y + dy, x + dx)
            if buf is not None:
                coords = tuple(slice(i*m, (i+1)*m) for i in (iz, dy, dx))
                yield buf, coords


def pending(bz, ys, xs, pool, sink, interrupt):
    current = None
    for z in range(bz.start - 1, bz.stop):
        if interrupt and interrupt():
            raise InterruptedError('requested a stop')
        upper = Plane(z + 1, ys, xs, pool, sink) if z + 1 < bz.stop else None
        if (current and current.todo) or (upper and upper.todo):
            yield z, current, upper
        current = upper


def slabs(source, items, ys, xs, m, worker):
    """Read in increasing z order. Only the producer reads the source."""
    current = next(items, None)
    last, above, future = None, None, None

    def read(z):
        if worker is None:
            return input_slab(source, z, ys, xs, m)
        return worker.submit(input_slab, source, z, ys, xs, m).result()

    while current is not None:
        z, plane, upper = current
        below = above if last == z - 1 else read(z)
        above = read(z + 1) if future is None else future.result()
        future = None
        current = next(items, None)
        if worker is not None and current is not None and current[0] == z + 1:
            future = worker.submit(input_slab, source, z + 2, ys, xs, m)
        yield z, plane, upper, below, above
        last = z


def add_crop(model, raw, axis, w, targets):
    # The CT and outward axis are the model's only inputs.
    prob, cov = model(raw, axis)
    if tuple(prob.shape) != raw.shape or cov.shape != prob.shape:
        raise RuntimeError('invalid predictor output shape')
    if prob.device != w.device or cov.device != w.device:
        raise ValueError('same device required for model and accumulator')
    if not bool(torch.isfinite(prob).all() & torch.isfinite(cov).all()):
        raise ArithmeticError('nonfinite crop')
    a, b = prob.float() * w, cov.float() * w
    for cell, sl in targets:
        cell[0].add_(a[sl])
        cell[1].add_(b[sl])


@torch.inference_mode()
def stream(source, sink, model, control, requested=None, batch=6, m=128, device='cpu',
           log=50, interrupt=None, prefetch=False):
    if not isinstance(m, int) or m < 2 or m > 128 or not isinstance(batch, int) or batch < 1:
        raise ValueError('invalid tile settings')
    if len(source.shape) != 3 or source.dtype != np.dtype('uint8'):
        raise TypeError('expected a zyx uint8 array')
    if not (len(control) > 0 and control.shape[1] == 3 and np.isfinite(control).all()
            and np.all(np.diff(control[:, 0]) > 0)):
        raise ValueError('centreline order')
    bounds = section(source.shape, requested)
    bz, by, bx = blocks(bounds, m)
    w = torch.as_tensor(gaussian(m), device=device)
    h = min(len(by), batch)
    width = min(len(bx), batch)
    pool = Buffers(live_blocks(h, width), m, device)
    n = seen = blank = finished = 0
    started = time.monotonic()
    with (ThreadPoolExecutor(max_workers=1) if prefetch else nullcontext()) as worker:
        for ys, xs in itertools.product(groups(by.start, by.stop, batch), groups(bx.start, bx.stop, batch)):
            pairs = pending(bz, ys, xs, pool, sink, interrupt)
            for z, plane, upper, below, above in slabs(source, pairs, ys, xs, m, worker):
                for y in range(ys.start - 1, ys.stop):
                    if interrupt and interrupt():
                        raise InterruptedError('requested a stop')
                    wrote = 0
                    for x in range(xs.start - 1, xs.stop):
                        targets = list(contributions((plane, upper), y, x, m))
                        if not targets:
                            continue
                        seen += 1
                        raw = make_tile(below, above, y-ys.start+1, x-xs.start+1, m)
                        if np.count_nonzero(raw) < raw.size * .05:
                            blank += 1
                        else:
                            add_crop(model, raw, direction(control, (z, y, x), m), w, targets)
                            n += 1
                            if log and (n == 1 or n % log == 0):
                                print('evaluated', n, 'empty', blank, 'written', finished,
                                      'seconds', round(time.monotonic() - started, 2), flush=True)
                        if plane is not None:
                            # No later crop can affect (z, y, x), including at a padded edge.
                            wrote += plane.write(y, x, bounds, m, sink)
                    if wrote:
                        sink.flush()
                        finished += wrote
                if plane is not None and (plane.todo or plane.active):
                    raise RuntimeError('incomplete output plane')
                del below, above
            if pool.live:
                raise RuntimeError('unreleased overlap storage')
    return dict(tiles=seen, evaluated=n, empty=blank, output_blocks=finished,
                peak_overlap_blocks=pool.peak, peak_overlap_bytes=pool.peak * 2 * m**3 * 4,
                seconds=time.monotonic()-started)
