# Planning the thirteen original evaluation ranges

The [offline planner](regions.py) reads only the [published scan catalogue](upstream/scrolls.tsv). It runs from the `recto` directory on Python 3.10 or later with the standard library. It prints one JSON object per job. It never requests a scan, allocates a GPU, launches an evaluation or writes a store.

```sh
python regions.py
python regions.py --scroll 0211 --parts 3
python test_regions.py
```

After installing the [inference dependencies](README.md#quick-start), compare the planner against the actual runner with `python test_regions.py --runner`. The tests cover 13 volumes, four group sizes, four split counts and all 676 resulting jobs. To inspect a specific original on disk, run the inference planner itself.

```sh
python runner/infer.py --volume /data/scan.zarr --scroll 0211 --z 12944:19416 --plan
```

## How many model calls?

These are the highest thirds of the listed original scans, using `floor(2 × size_z / 3)` through the end, with the stop excluded. Use the [organizers' current definition](https://scrollprize.org/prizes#3d-ink-detection-prize) for judging. Different reconstructions require the same physical region. These are planning figures for a single job per original and the default lateral group size of 6. No text recovery is implied.

| Output options | Earliest input z | Different crops | Scheduled before skipping empty crops | Model hours at 1 s per call |
|---|---:|---:|---:|---:|
| `--scroll 0125 --z 13893:20840` | 13,696 | 251,384 | 332,024 | 92.2 |
| `--scroll 0191 --z 12651:18977` | 12,416 | 233,428 | 308,308 | 85.6 |
| `--scroll 0211 --z 12944:19416` | 12,800 | 212,992 | 284,752 | 79.1 |
| `--scroll 0257 --z 12581:18872` | 12,416 | 228,939 | 302,379 | 84.0 |
| `--scroll 0268 --z 9888:14833` | 9,728 | 368,640 | 492,840 | 136.9 |
| `--scroll 0358 --z 9829:14744` | 9,600 | 157,604 | 212,544 | 59.0 |
| `--scroll 0800 --z 16198:24298` | 16,000 | 405,665 | 538,265 | 149.5 |
| `--scroll 0813 --z 11328:16993` | 11,136 | 188,416 | 251,896 | 70.0 |
| `--scroll 0826 --z 11280:16920` | 11,136 | 194,350 | 258,750 | 71.9 |
| `--scroll 1203 --z 12651:18977` | 12,416 | 157,300 | 206,388 | 57.3 |
| `--scroll 1218 --z 15498:23247` | 15,360 | 230,702 | 303,800 | 84.4 |
| `--scroll 1447 --z 16198:24297` | 16,000 | 291,785 | 385,385 | 107.1 |
| `--scroll 1545 --z 13974:20961` | 13,824 | 201,600 | 266,616 | 74.1 |
| **All 13** | | **3,122,805** | **4,143,947** | **1,151.1** |

The [timed example](README.md#measured-cost) measured a one-second median on four warm crops. The last column multiplies that value by the scheduled count for illustration. Empty crops can save time. Input transfer, startup, writing results, hardware and other work can add time. This is neither a wall-clock limit nor a measure of completed scans.

Output blocks are 128³ voxels. A crop covers 256³. If z, y and x are the numbers of output blocks along the axes, distinct crops number `(z+1)(y+1)(x+1)`. At group size g, scheduled crops number `(z+1)(y+ceil(y/g))(x+ceil(x/g))`. The latter includes repeated work at group boundaries. `output_uncompressed_bytes` counts complete allocated output blocks before compression, including boundary blocks.

## Which input chunks do I need?

The output interval alone is insufficient. Round it outward to complete 128-voxel blocks and include one more block on **each** side of each axis, clipped to the original dimensions. The planner reports this as `input_extent_zyx`. For example, PHerc. 211 starts at output slice 12,944. Its first block starts at 12,928, so input begins at 12,800. Keep the full lateral extent unless explicitly testing a smaller region.

* Keep the original full shape and global coordinates. A cropped array with indices reset to zero changes the answer.
* Add `--allow-sparse` on the first run only if a local mirror deliberately omits **known** all-zero chunks with a zero fill value. Use the same option on resume. An interrupted download is not such a mirror. Verify the source manifest or use the public reader.
* For several workers, divide the **output** into disjoint z ranges. The planner keeps internal cuts on multiples of 128 and assigns separate stores. Supply the same input, parameters and weights for each run, and choose one device per worker. Adjacent jobs still read some common input. More splits can cost additional calls.
* Each result has full global shape. Read only the recorded `papyrus.zyx` bounds once the completion flag is true. Values outside the bounds are unobserved. Avoid combining different stores by treating all implicit fill as measured zeros.

## Evaluation and rendering

Use one display rule across all manuscripts. Our preferred rendering takes the maximum of five nearest-voxel samples on the recto normal at offsets −2, −1, 0, +1 and +2. Keep the [published benchmark](EVALUATION.md) at that radius.

We also checked a seven-position maximum on the same stored v2 predictions. The four development and follow-up manuscripts gave mean ink AP of 69.13% at five and 69.47% at seven. Mean joint AP rose from 71.22% to 72.41%. One scan lost 0.505 percentage points of ink AP, narrowly exceeding our 0.5-point tolerance. This exploratory comparison leaves the five-position preference in place. Seven positions span six voxel spacings between the two outer sample centers. It costs no extra model calls if the scores already cover that depth.

The two PHerc. 1447 [development block lists](evaluation/blocks.json) lie below z = 14,464. The original reserved region begins at 16,198. These public marks helped choose detector settings. They did not fit the learned field weights. See [training and evaluation provenance](PROVENANCE.md) for the distinction.
