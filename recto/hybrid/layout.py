"""MIT. Plan an exact rectangular overlap schedule without loading a model."""
from dataclasses import asdict, dataclass


def sizes(n):
    """Smallest block count attaining each different number of groups."""
    k = 1
    while k <= n:
        yield k
        count = (n - 1) // k
        if not count:
            break
        k = (n - 1) // count + 1


@dataclass(frozen=True)
class Layout:
    rows: int
    columns: int
    stage: bool
    device_pairs: int
    host_pairs: int
    slab_bytes: int
    pair_bytes: int
    calls: int
    reads: int

    @property
    def overlap_bytes(self):
        return self.device_pairs * self.pair_bytes

    @property
    def host_bytes(self):
        # Two input buffers, one new slab and one source array of the same size.
        # Additional decoding, output, model and allocator storage is separate.
        return 4 * self.slab_bytes + self.host_pairs * self.pair_bytes

    def describe(self):
        return dict(**asdict(self), overlap_bytes=self.overlap_bytes,
                    host_tile_and_sum_bytes=self.host_bytes)


def layout(shape, rows, columns, m, stage):
    """Storage bound for a specified group and output size in whole blocks."""
    z, y, x = shape
    if not all(type(n) is int and n > 0 for n in (*shape, rows, columns, m)):
        raise ValueError("positive integer dimensions required")
    if rows > y or columns > x:
        raise ValueError("group larger than region")
    u = (y - 1) // rows + 1
    v = (x - 1) // columns + 1
    area = rows * columns
    row_front = columns + min(2, columns)
    if stage:
        # Only the open row and the start of the next row can be active in
        # each plane. A previous row's CPU slot is free before its next use.
        hot = min(2, z) * min(area, row_front)
        cold = area
    else:
        hot = min(min(z, 2) * area, area + row_front)
        cold = 0
    return Layout(rows, columns, stage, hot, cold,
                  (rows + 2) * (columns + 2) * m**3, 8 * m**3,
                  (z + 1) * (y + u) * (x + v), (z + 2) * (y + 2*u) * (x + 2*v))


def choose(shape, overlap_bytes, host_bytes, m=128, *, allow_staging=True):
    """Minimize scheduled crops. Never use more than the two stated budgets."""
    if len(shape) != 3 or not all(type(n) is int and n > 0
                                  for n in (*shape, m, overlap_bytes, host_bytes)):
        raise ValueError("positive integer dimensions and budgets required")
    best = key = None
    for h in sizes(shape[1]):
        for w in sizes(shape[2]):
            plan = layout(shape, h, w, m, False)
            if allow_staging and plan.overlap_bytes > overlap_bytes:
                plan = layout(shape, h, w, m, True)
            if plan.host_bytes > host_bytes or plan.overlap_bytes > overlap_bytes:
                continue
            rank = (plan.calls, plan.reads, plan.stage, plan.host_bytes,
                    plan.overlap_bytes, plan.rows, plan.columns)
            if key is None or rank < key:
                best, key = plan, rank
    if best is None:
        raise ValueError("insufficient budget for one block (72 MiB of input slabs and "
                         "16 MiB per active sum pair at block size 128)")
    return best
