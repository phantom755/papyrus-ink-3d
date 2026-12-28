"""MIT. Offline crop and overlap plans for all thirteen original reserved ranges."""
import argparse
import json
from pathlib import Path
import sys

from layout import choose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regions import catalogue


def estimates(overlap_mib, host_mib, *, allow_staging=True):
    for scroll, shape, start in catalogue():
        nz, ny, nx = ((s + 127)//128 for s in shape)
        nz -= start//128
        plan = choose((nz, ny, nx), overlap_mib*1024**2, host_mib*1024**2,
                      allow_staging=allow_staging)

        def calls(group):
            return (nz+1) * (ny + (ny+group-1)//group) * (nx + (nx+group-1)//group)

        yield dict(scroll=scroll, distinct=(nz+1)*(ny+1)*(nx+1),
                   sum_transfer_bytes_if_fresh=2*nz*ny*nx*plan.pair_bytes if plan.stage else 0,
                   standard_6=calls(6), stream_12=calls(12), **plan.describe())


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--overlap-mib", type=int, default=1024)
    p.add_argument("--host-mib", type=int, default=8192)
    p.add_argument("--device-only", action="store_true", help="keep all sums on the compute device")
    args = p.parse_args()
    try:
        rows = list(estimates(args.overlap_mib, args.host_mib, allow_staging=not args.device_only))
    except ValueError as exc:
        p.error(str(exc))
    for row in rows:
        print(json.dumps(row))
    counts = {k: sum(r[k] for r in rows) for k in ("distinct", "standard_6", "stream_12", "calls")}
    peak = {k: max(r[k] for r in rows) for k in ("overlap_bytes", "host_tile_and_sum_bytes")}
    print(json.dumps(dict(scheduled_before_empty_skip=counts, peak_per_job=peak)))


if __name__ == "__main__":
    main()
