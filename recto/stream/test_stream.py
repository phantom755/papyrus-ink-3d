"""MIT. Reproduce the scheduling counts and compare outputs with v2. No network or weights."""
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import json

import numpy as np
import torch
import zarr

import run
import infer as original
from sources import catalogue
from test_buffers import AXIS, Sink, Source, example, reader
from test_cli import smoke
from volume import stream as original_stream


def plans():
    rows = catalogue(run.RUNNER.parent / "upstream")
    assert len(rows) == 13
    totals = {}
    for width in (1, 6, 12, 17, 22, 24):
        counts = []
        for row in rows.values():
            shape = tuple(int(row["size_" + d]) for d in "zyx")
            bounds = ((int(row["reserved_z_start"]), shape[0]), (0, shape[1]), (0, shape[2]))
            expected = original.describe(shape, bounds, width)
            plan = run.describe(shape, bounds, width)
            for key in ("distinct_crops", "scheduled_before_empty_skip", "output_blocks", "output_uncompressed_bytes"):
                assert plan[key] == expected[key]
            assert plan["padded_input_bytes_upper_bound"] == expected["streaming_input_upper_bound_bytes"]
            assert plan["overlap_buffer_upper_bound_bytes"] <= expected["overlap_buffer_upper_bound_bytes"]
            counts.append(plan)
        totals[width] = sum(q["scheduled_before_empty_skip"] for q in counts)
        assert sum(q["distinct_crops"] for q in counts) == 3_122_805
        peak = max(q["overlap_buffer_upper_bound_bytes"] for q in counts)
        print("Group", width, "scheduled", totals[width], "overlap MiB", peak // 2**20)
    assert totals[6] == 4_143_947 and totals[12] == 3_603_566


def equivalent():
    rng = np.random.default_rng(9618)
    count = 0
    for i in range(24):
        m = int(rng.integers(2, 9))
        shape = tuple(int(n) for n in rng.integers(2, 12*m+1, size=3))
        raw = rng.integers(0, 255, size=shape, dtype="u1")
        if i % 5 == 0:
            raw[:] = 0
        if i % 3 == 0:
            raw[:3*m, :4*m, :4*m] = 0
        bounds = tuple((n//9, max(n//9+1, n-i%5)) for n in shape)
        group = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 12, 24]))
        previous = {}
        for j in range(3):
            src = Source(raw)
            sink = Sink(bounds, m, previous)
            calls = []

            def model(x, axis):
                calls.append((x.tobytes(), axis.tobytes()))
                return reader(x, axis)

            original_stream(src, sink, model, AXIS, bounds, group, m, log=0)
            oracle = sink.written, sink.order, src.reads, calls
            for prefetch in (False, True):
                assert example(raw, bounds, m, group, prefetch, previous) == oracle
                count += 1
            previous = {k: v for k, v in sink.written.items() if j > 0 or rng.uniform() < .69}
    print(count, "exact v2 comparisons including sources, model inputs, order and output bytes")


def cli():
    with TemporaryDirectory() as directory:
        d = Path(directory)
        axis = d / "axis.json"
        axis.write_text(json.dumps(dict(control_points=[dict(z=0, x=30, y=30)])), encoding="utf-8")
        data = d / "source.zarr"
        src = zarr.open_group(str(data), mode="w")
        arr = src.create_dataset("0", dtype="u1", shape=(117, 116, 115), chunks=(80, 80, 80), dimension_separator="/")
        raw = np.random.default_rng(71).integers(0, 256, size=arr.shape, dtype="u1")
        arr[:] = raw
        out = d / "out.zarr"
        stop = d / "paused"
        args = ["--volume", str(data), "--umbilicus", str(axis), "--voxel-um", "9.366",
                "--device", "cpu", "--output", str(out), "--stop-file", str(stop),
                "--z", "22:65", "--x", "0:57", "--y", "9:109", "--log", "0"]
        with redirect_stdout(io.StringIO()):
            plan = run.run(run.arguments(args + ["--plan"]), smoke)
            assert plan["distinct_crops"] == 8 and not out.exists()
            stop.touch()
            try:
                run.run(run.arguments(args), smoke)
            except InterruptedError:
                assert not out.exists()
            else:
                raise AssertionError("stop file ignored")
            stop.unlink()
            done = run.run(run.arguments(args + ["--prefetch"]), smoke)
            assert done["evaluated"] == 8 and done["verified"] == 1
            actual = zarr.open_group(str(out), mode="r")
            assert actual.attrs["complete"]
            vals = actual["0"][:]
            part = np.s_[22:65, 9:109, 0:57]
            np.testing.assert_array_equal(vals[part], raw[part])
            vals[part] = 0
            assert not vals.any()
            resumed = run.run(run.arguments(args + ["--resume", "--group", "2"]), smoke)
            assert resumed["evaluated"] == 0 and resumed["verified"] == 1
            try:
                original.run(original.arguments(args + ["--resume"]), smoke)
            except ValueError as exc:
                assert "different" in str(exc)
            else:
                raise AssertionError("mixed manifests")
            assert zarr.open_group(str(out), mode="r").attrs["complete"]
    print("CLI, 256-cube overlap, stop, resume and launcher separation OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    plans()
    equivalent()
    cli()
