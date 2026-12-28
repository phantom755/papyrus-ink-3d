# Fewer repeated crops with two memory budgets

A 256³ prediction contributes to as many as eight 128³ output blocks. At a boundary between groups, the same prediction may have to be computed again. This optional v2 launcher fits larger groups on a small GPU by moving unfinished sums to system memory. It uses the [streaming runner](../stream/README.md) for inputs and blending, with the same models as the [standard command](../README.md). It does not train the detector or change how it reads ink.

## Choose a budget

Run these examples from `recto`. For an offline estimate of all 13 original high-z ranges, Python's standard library is enough. No model or scan downloads are needed.

```sh
python hybrid/estimate.py
python hybrid/estimate.py --overlap-mib 1024 --host-mib 8192 --device-only
```

For inference, follow the [installation and weights instructions](../README.md#quick-start). On a compatible AMD system, see the [Radeon setup](../radeon/README.md) and add `--radeon` to the launcher. Use the same setting throughout a run. A small PHerc. 211 example follows. With `public`, planning reads the source header. Replace it with a local Zarr v2 path for local use.

```sh
python hybrid/launch.py --scroll 0211 --volume public --z 8576:8832 --y 3584:4096 --x 2560:2688 --overlap-mib 64 --host-mib 256 --plan
python hybrid/launch.py --scroll 0211 --volume public --z 8576:8832 --y 3584:4096 --x 2560:2688 --overlap-mib 64 --host-mib 256 --output demo.zarr
```

Bounds are global voxel indices with exclusive ends. An omitted axis covers its full extent. Omitting all bounds runs a whole scan, which can be expensive. Use `--scan-set december` for a supported [alternative reconstruction](../stream/README.md). Check `--plan` before starting.

- `--overlap-mib` limits the floating-point pairs on the compute device. Leave additional memory for model weights, activations, the Gaussian window, temporary arrays and the allocator.
- `--host-mib` covers four padded uint8 input slabs and the maximum number of saved pairs. Reserve additional memory for decoding, source and output caches, temporary arrays, Python and the OS. With `--device cpu` **both** budgets come from system RAM. Neither flag limits overall process memory.
- `--device-only` keeps all overlap sums on the compute device. Use this to avoid copies if they cost more than repeating crops. `--prefetch` reads the next input slab while the current one runs.
- Start a fresh output directory. Use `--stop-file PATH` for a controlled stop between rows or planes. Remove the stop file and repeat the same command with `--resume`. Completed blocks are verified. Unfinished sums are recalculated. The two budgets, staging and prefetch may change on resume. Use the same code, backend, weights, volume and bounds. Keep existing standard, stream and Radeon outputs with their original launchers.

## Schedule on the original ranges

| Compute overlap MiB | Host tiles and sums MiB | Staging allowed | Scheduled crops |
| ---: | ---: | :---: | ---: |
| 1,024 | 8,192 | No | 3,960,277 |
| 1,024 | 4,096 | Yes | 3,589,749 |
| 512 | 8,192 | Yes | 3,425,999 |
| 1,024 | 8,192 | Yes | 3,415,095 |
| 1,024 | 16,384 | Yes | 3,310,921 |
| 2,048 | 32,768 | Yes | 3,227,816 |
| 4,096 | 262,144 | Yes | 3,122,805 |

These are **planned calls before empty crops are skipped**, one job for each of the [original ranges](../REGIONS.md). The last row reaches the number of distinct crops. It illustrates the storage tradeoff. Splitting a region into more jobs can repeat work.

The standard group of six schedules 4,143,947 calls. Stream's group of twelve schedules 3,603,566. The hybrid defaults schedule 188,471 fewer than stream (5.23%) and 728,852 fewer than standard (17.59%). The largest planned overlap pool is 576 MiB. The highest host tile and sum allowance used is 8,128 MiB. The full set would move about 99.8 TB of sums across the device boundary, counting both directions. These are memory transfers inside a machine. Actual processing time also depends on occupancy, I/O and hardware.

## How the scheduler works

A pair holds the float32 weighted ink and coverage sums for one 128³ block (16 MiB total). A 128-voxel input slab has one block of lateral padding on every side. The planner searches fixed rectangular groups across y and x. It keeps the smallest group dimension for every attainable number of groups, because larger dimensions with that count need at least as much buffer space. It minimizes scheduled calls, then padded input blocks. Ties prefer keeping all sums on the device, then smaller buffers.

Within a group, the runner processes crops in z, y, x order. When a block has received the last contribution from the current z, its partial sums can wait in ordinary host RAM. The runner restores them before the next contribution. All arithmetic, normalization and rounding remain on the original compute device. A saved pair only contributes to its own output block. Inference still receives one raw crop and its axis direction. Each incomplete block receives the same ordered contributions as before.

## Verification

```sh
python hybrid/test_estimate.py
python hybrid/test_exchange.py
python hybrid/test_launch.py
```

The CPU checks cover 960 small schedules against the standard runner, 1,000 random comparisons against exhaustive group searches, long strips, blank and partial regions, injected interruptions and restoration of a damaged output block. The launcher test uses a synthetic reader with 256³ inputs. The offline estimate test has no third-party dependencies.

### PHerc. 211 example

On a Radeon RX 7900 XTX with PyTorch 2.9.1 and ROCm 7.2.1, the example above used 72 local CT blocks. One warmed detector ran each case twice, in forward then reverse order with a fresh output each time. The timers include local input, output, final verification and device synchronization. They exclude model loading and warmup. Prefetch was off. The workstation also had background activity.

| Schedule | Peak overlap on GPU | Evaluations | Elapsed seconds |
| --- | ---: | ---: | ---: |
| Stream, group 2 | 64 MiB | 36 | 128.18, 127.45 |
| Hybrid, 64 MiB overlap and 256 MiB host budget | 64 MiB | 30 | 105.79, 106.09 |
| Stream, group 12 | 96 MiB | 30 | 106.83, 105.89 |

With the same 64 MiB of GPU overlap storage the hybrid runs used 17.1% less time on average. The larger stream group was about as fast on this small region. Peak allocated device memory for the entire hybrid calculation was 8.08 GB. Eight pairs were saved and restored, moving 256 MiB. The results do not predict a full-volume speedup or an accuracy change.

All six runs produced the same 16,777,216 bytes in the requested region. The SHA-256 for the uncompressed uint8 values in z, y, x order was `37d4afd361380ba45fab458457a5eb87cafea703b2b022a80c4dd1c0a2007b98`. Device, library and precision differences may change the values on other systems.

A separate run with prefetch was stopped after requesting an interruption at the 14th evaluation. One output block was already durable. Resume kept that block, evaluated 28 crops for the remaining seven blocks and verified the identical eight-block result. A second resume verified all blocks with zero evaluations. The two blocks shared with the [earlier Radeon example](../radeon/README.md) also matched.
