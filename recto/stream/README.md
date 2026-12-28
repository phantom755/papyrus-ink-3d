# Streaming large volumes with Papyrus Ink 3D v2

This optional command uses the [v2 detector](../runner/detector.py) and the same weights as [the standard runner](../README.md). It releases each overlap buffer as soon as a block is complete. A larger group then needs fewer repeated predictions at its boundaries. One extra switch enables reading the next input slab while the detector runs.

**For ongoing jobs, keep using the command and code revision that started the output.** The original launcher and its files are unchanged. The streaming launcher records its own code and input identity. Start it with a new output directory.

## Try the original volumes

Run the [v2 installation steps](../README.md#quick-start) first. Run all commands below from `recto`. This example checks the header and prints a plan for a small region of PHerc. 211. It writes no prediction.

```sh
python stream/run.py --scroll 0211 --volume public --z 12800:12928 --y 2816:2944 --x 3712:3840 --plan
```

For inference, replace `--plan` with `--output PATH` and optionally add `--prefetch`. Supply a local Zarr v2 array or parent group in place of `public` to read from disk. Bounds are in global voxels and exclude the stop value. Omit all three bounds only for a whole scan. A full run can require significant compute, bandwidth and storage. See `python stream/run.py --help` for the remaining options. The [offline planner](../REGIONS.md) for original volumes accepts `--group 12`.

* The stream command defaults to the original catalogue and groups of 12 × 12 lateral output blocks. Each block has 128³ voxels. Use `--group 6` to reduce memory use. Group size changes scheduling only. The input to each detector call is one 256³ cube and the direction derived from the selected umbilicus.
* The crop grid and the order of the Gaussian-weighted contributions to each voxel stay fixed. The scheduler holds a pool of unfinished sums. No detector features pass from one crop to another. A separate worker can fetch the next slab with `--prefetch`. The current and next slab normally suffice without prefetch. Additional arrays are needed for decoding and padding.
* To pause, pass `--stop-file PATH` and create that file when you want the runner to stop. After clearing the stop file, run the same command with `--resume`. You may change group size or prefetch. Resume verifies completed blocks and recomputes damaged ones. Use one writer per directory.

## Cost on the thirteen original ranges

The counts below come from planning one job for each original high-z range. They include empty crops, which can be skipped during execution. There are 3,122,805 different positions. Group boundaries can schedule a crop more than once.

| Launcher | Group | Scheduled crops | Peak overlap sums | One padded host slab |
|---|---:|---:|---:|---:|
| Standard | 6 | 4,143,947 | 1,152 MiB | 128 MiB |
| Stream | 6 | 4,143,947 | 704 MiB | 128 MiB |
| Stream | 12 | 3,603,566 | 2,528 MiB | 392 MiB |
| Stream | 17 | 3,430,420 | 4,928 MiB | 722 MiB |
| Stream | 22 | 3,335,132 | 8,128 MiB | 1,152 MiB |

At group 12 the plan schedules **540,381 fewer crops** than the original default, a 13.04% reduction. The overlap figures exclude the model, working tensors, host inputs and library allocations. The stream default uses more memory than the standard default. Actual time depends on empty space, hardware and storage. No end-to-end GPU speedup or improvement in text recognition is inferred from these counts.

## Optional December 2026 scans

`--scan-set december` selects the fixed December catalogue for all manuscripts. Ten entries change and PHerc. 800, 826 and 1545 retain their original scans. Only use this mode for coordinates in the selected reconstruction. The standard original catalogue remains the baseline for evaluation. This adapter does not establish that one scan reads better than another.

For the packed scans use Python 3.12 with a compatible wheel for [vc-delta3d 0.3.2](https://pypi.org/project/vc-delta3d/0.3.2/). The first command adds the optional codec. The second prints the catalogue offline. The third checks a public scan header and prints a small plan.

```sh
python -m pip install vc-delta3d==0.3.2
python stream/reconstructions.py
python stream/run.py --scroll 1447 --scan-set december --volume public --z 13312:13440 --y 2816:2944 --x 3712:3840 --plan
```

For native packed Zarr v3 use `--volume public`. A local copy must be unpacked to Zarr v2 at full dimensions with the same orientation, resolution and voxel values. The packed reader checks the layout, indexed byte ranges, CRC32C of the index and the decoded size. It requests adjacent compressed pieces together up to two MiB per range. Each range must match the object version from its index. Missing pieces and explicit S3 missing-key responses for the requested shard supply zero fill. Other errors stop the run.

The [recorded matrices](reconstructions.json) map newer xyz coordinates to original xyz. [The adapter](reconstructions.py) inverts them to carry the original umbilicus to the new scan, then restores zyx order. Beyond the ends of a mapped centerline the runner holds its nearest endpoint constant. The estimated starting interval maps the original high-z plane at four corners and adds an eight-voxel margin. Use it to plan coverage only. The [competition rules](https://scrollprize.org/prizes#3d-ink-detection-prize) reserve the same physical region in every reconstruction. These estimates confer no training permission. No training is performed here.

## Reproduce the checks

```sh
python stream/test_buffers.py
python stream/test_stream.py
python stream/test_packed.py
```

The first two checks are offline and require no model download. They cover 288 buffer and restart schedules, input failures, concurrent reads, 144 exact comparisons with the original runner, CLI recovery and incompatible manifests. The third uses the optional codec offline. Add `--online` to check the 13 headers or `--sample` to verify two public PHerc. 1447 windows against stored digests. The sample check verified 13,014,392 decoded values with 21 successful requests and 9,791,600 response bytes in the reference run. Request counts can vary.

A separate production-size identity check on a 512³ block of PHerc. 211 reproduced all 16,777,216 interior values in both schedulers after 27 overlapping calls. Eight stored chunks verified. Resume issued zero new predictions. Identity tests check the loader and reconstruction path. The model evaluation remains [the v2 comparison](../EVALUATION.md).

## Sources and licensing

The new code is MIT licensed. The geometry transforms are from [Andreas Hadjinicolaou’s vctomo-align](https://github.com/AndreasHad04/vctomo-align/tree/ab5b5635fa570e5dbc02ca770ab1e6426f717f1e) under [MIT](LICENSE-vctomo-align). Credit the [Vesuvius Challenge](https://scrollprize.org/data) for the CT data. The [original umbilicus files](../upstream/umbilicus) and their transformations retain their [CC BY-NC 4.0 terms](../licenses/LICENCE-axis.md). See [v2 provenance](../PROVENANCE.md) for the remaining software, model and data terms. This directory includes no CT voxels or model weights.
