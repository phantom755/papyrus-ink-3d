"""MIT. Stage unfinished float32 overlap sums in ordinary system memory.

All inference, additions, normalisation and rounding use the original compute
device. Only completed half sums cross the device boundary. A staged pair is
restored before it receives the next contribution, preserving addition order.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import torch

from layout import layout

STREAM = Path(__file__).resolve().parents[1] / "stream"
sys.path.insert(0, str(STREAM))
from buffers import Buffers, add_crop, contributions, pending, slabs
from plan import blocks, direction, gaussian, groups, make_tile, section


class Backing:
    """At most one unfinished block per (y, x) awaits the next input plane."""

    def __init__(self, limit):
        self.limit = limit
        self.waiting = {}
        self.free = []
        self.allocated = 0
        self.sent = 0
        self.restored = 0

    def save(self, upper, y, x):
        if upper is None or (y, x) not in upper.todo:
            return
        k = y, x
        if k in self.waiting:
            raise RuntimeError("unconsumed sums on previous plane")
        pair = upper.active.pop(k)
        if self.free:
            slot = self.free.pop()
        else:
            if self.allocated >= self.limit:
                raise RuntimeError("host overlap storage bound exceeded")
            slot = torch.empty_like(pair, device="cpu")
            self.allocated += 1
        # Blocking copies also make the slot safe to reuse on the next plane.
        slot.copy_(pair)
        self.waiting[k] = (upper.z, slot)
        upper.pool.release(pair)
        self.sent += 1

    def restore(self, lower, y, x):
        if lower is None:
            return
        for k in ((y, x), (y, x+1), (y+1, x), (y+1, x+1)):
            if k not in self.waiting:
                continue
            z, slot = self.waiting.pop(k)
            if z != lower.z or k not in lower.todo or k in lower.active:
                raise RuntimeError("staged overlap does not match the current output")
            lower.cell(*k).copy_(slot)
            self.free.append(slot)
            self.restored += 1

    def finish(self):
        if self.waiting or self.sent != self.restored or len(self.free) != self.allocated:
            raise RuntimeError("unconsumed host overlap storage")


@torch.inference_mode()
def stream(source, sink, model, control, bounds, plan, *, m=128, device="cpu",
           log=50, interrupt=None, prefetch=False):
    if type(m) is not int or not 2 <= m <= 128:
        raise ValueError("invalid block size")
    if len(source.shape) != 3 or source.dtype != np.dtype("uint8"):
        raise TypeError("expected a zyx uint8 array")
    if not (len(control) and control.shape[1] == 3 and np.isfinite(control).all()
            and np.all(np.diff(control[:, 0]) > 0)):
        raise ValueError("centreline order")
    bounds = section(source.shape, bounds)
    bz, by, bx = blocks(bounds, m)
    shape = (len(bz), len(by), len(bx))
    if plan != layout(shape, plan.rows, plan.columns, m, plan.stage):
        raise ValueError("plan and region disagree")
    weight = torch.as_tensor(gaussian(m), device=device)
    hot = Buffers(plan.device_pairs, m, device)
    cold = Backing(plan.host_pairs)
    n = seen = blank = finished = 0
    started = time.monotonic()
    windows = product(groups(by.start, by.stop, plan.rows), groups(bx.start, bx.stop, plan.columns))
    with (ThreadPoolExecutor(max_workers=1) if prefetch else nullcontext()) as worker:
        for ys, xs in windows:
            items = pending(bz, ys, xs, hot, sink, interrupt)
            for z, lower, upper, below, above in slabs(source, items, ys, xs, m, worker):
                for y in range(ys.start-1, ys.stop):
                    if interrupt and interrupt():
                        raise InterruptedError("requested a stop")
                    wrote = 0
                    for x in range(xs.start-1, xs.stop):
                        if plan.stage:
                            cold.restore(lower, y, x)
                        targets = list(contributions((lower, upper), y, x, m))
                        if not targets:
                            continue
                        seen += 1
                        raw = make_tile(below, above, y-ys.start+1, x-xs.start+1, m)
                        if np.count_nonzero(raw) < raw.size * .05:
                            blank += 1
                        else:
                            axis = direction(control, (z, y, x), m)
                            add_crop(model, raw, axis, weight, targets)
                            n += 1
                            if log and (n == 1 or n % log == 0):
                                print("evaluated", n, "empty", blank, "written", finished,
                                      "seconds", round(time.monotonic()-started, 2), flush=True)
                        if lower is not None:
                            wrote += lower.write(y, x, bounds, m, sink)
                        # No other input at this z can touch this block's sums.
                        if plan.stage:
                            cold.save(upper, y, x)
                    if wrote:
                        sink.flush()
                        finished += wrote
                if lower is not None and (lower.todo or lower.active):
                    raise RuntimeError("incomplete lower plane")
                del below, above
            cold.finish()
            if hot.live:
                raise RuntimeError("unreleased device overlap storage")
    return dict(tiles=seen, evaluated=n, empty=blank, output_blocks=finished,
                peak_device_pairs=hot.peak, peak_host_pairs=cold.allocated,
                staged_pairs=cold.sent, restored_pairs=cold.restored,
                sum_transfer_bytes=(cold.sent+cold.restored)*plan.pair_bytes,
                seconds=time.monotonic()-started)
