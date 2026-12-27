# Evaluating the second detector

This measures whether a score separates ink from nearby background and stays near a given surface. No score below counts readable letters. Expert assessment on unseen text is a separate test.

## Development measurements

The same annotated positions were evaluated for the [first entry](../README-v1.md) and [this version](README.md). The latter uses the local depth field, enhanced Argus branch, Reader V4 and M7. These five areas were used repeatedly during development. We selected the candidate before running the additional tests below.

| Original CT | Method | Thin AP ↑ | Joint AP ↑ | Relative flank signal ↓ |
|---|---|---:|---:|---:|
| PHerc. 841 | First entry | 0.6672 | 0.6719 | 0.2192 |
| PHerc. 841 | Second version | **0.7392** | **0.7482** | **0.1897** |
| PHerc. 1447 | First entry | 0.7017 | 0.6621 | 0.1475 |
| PHerc. 1447 | Second version | **0.7263** | **0.6893** | **0.1193** |

**Thin AP** is average precision of the maximum from −2 to +2 native voxels along the surface normal, using the nearest voxel at each step. **Joint AP** uses the same central ink scores against two equally weighted groups of negatives. One group contains central blank-site scores and the other contains the larger score at ±6 voxels from each positive. Each group’s total weight equals the positive weight. **Relative flank signal** is the ratio of mean response at those two side positions to mean central response on positive sites. Marks on neighbouring leaves may be real, so this last measure is only a diagnostic.

PHerc. 841 has 60,213 points in three regions. PHerc. 1447 has 273,267 in two. Averages give equal weight to regions on the same scroll. The original 841 result lacked the outermost positive-direction sample at one blank site. Both methods include that position for thin AP and exclude it for joint AP. Scoring compares whole groups of equal-valued predictions at a time.

### What the comparison can show

In development we screened 309 distinct sets of stored predictions and 1,683 arithmetic blends on matched coverage. These include related variants and approximations. They are not independent experiments. Averaging thin and joint AP equally within each manuscript and weighting the two manuscripts equally gave 0.6757 for the first entry and 0.7258 for this detector. The best blend of rounded predictions added 0.00085, below the chosen improvement threshold of 0.003. It also lost ground on a stricter spatial subset, so we kept this detector. A check that omitted one region at a time selected the same single method in three of five runs.

The model search creates optimism. Spatial resampling within regions also shows that the gain on PHerc. 1447 is uncertain. The central 95% ranges for the paired change in thin AP with 1,600 draws of blocks with a side of 256 voxels were +0.042 to +0.127 on 841 and −0.003 to +0.049 on 1447. They quantify variation across places and leave the selection bias intact.

The original method used the public ATLAS-mini-H model. As an additional sensitivity check, we omitted rays if their contributing cubes could intersect any of its 17,098 recorded geometry windows expanded by eight voxels per side. That left 19,033 points on 841 and 151,460 on 1447. The mean of the four AP measurements was 0.6706 for the first version and 0.7377 for the second. This check cannot rule out prior exposure by every upstream model.

### Reproduce the development protocol

Keep the original repository files alongside `recto`. From `recto`, install the [inference dependencies and weights](README.md) first. The benchmark reuses the first version’s pinned reference files and label reader. It does not load its model during evaluation of the second version.

```bash
python -m pip install -r evaluation/requirements.txt
python evaluation/test_development.py
python evaluation/sparse_surface.py
python evaluation/development.py --scroll 0841 --work check --fetch-references --check-only
python evaluation/development.py --scroll 1447 --work check --fetch-references --check-only
```

To run the 590 and 431 full CT crops respectively, use the downloaded references with the following commands. Each writes a new `result.json` in the corresponding subdirectory of `check`. Use fresh work directories for distinct runs or pass `--references PATH` for the existing manuscript-specific reference directory.

```bash
python evaluation/development.py --scroll 0841 --work check --volume public
python evaluation/development.py --scroll 1447 --work check --volume public
python evaluation/surface_841.py --work check --volume public
```

The scripts read the original CT at native resolution. They can also use a local CT store via `--volume PATH`. They sample the eight overlapping crop outputs at the required locations and combine them with the production weights. Geometry is used by the evaluator to address the outputs. It is not passed into any model call. These commands reproduce the selected detector’s main measurements. They do not repeat the search across discarded variants or all sensitivity analyses.

## Another way to score the PHerc. 841 development set

[DeepakEz’s benchmark](https://github.com/ScrollPrize/villa/pull/2877) measures receiver operating characteristic area (AUC) at the surface and on a slab. Each of the same 60,213 points contributes once. Sample at integer steps along the normal, with trilinear interpolation of the completed volume at each step. The maximum over a symmetric slab uses all the samples including the endpoints. Give each of the three segments equal weight. Higher values mean better separation of marked ink and background. These values are different from average precision.

| Prediction | Point AUC | AUC within ±2 | AUC within ±4 |
|---|---:|---:|---:|
| Papyrus Ink 3D, second version, native resolution | 0.7985 | 0.8422 | 0.8603 |
| Tang, published half-resolution volume | 0.8764 | 0.8817 | 0.8778 |

We measured both rows at the same labelled positions using [these interpolation functions](evaluation/sparse_surface.py). The first row uses native 8-bit predictions. The comparison reads [Yupeng Tang’s published half-resolution array](https://huggingface.co/datasets/yupengtang/vesuvius-3d-ink/tree/97c3af8ea934d38cb1115c3038dbb57df3f01738/PHerc0841.zarr/1) at coordinates shifted by half a native voxel and divided by two. Its point and ±4 results reproduce [the author’s scores](https://github.com/yupengtang/vesuvius-3d-ink/blob/ed4f05e5336252f7810efc821ca03fab2d207175/benchmark/results_0841.json) to four decimals. The author also reports 0.8747 and 0.8784 at native resolution. We did not run that implementation.

The command above reproduces the first row. To check the published comparison, see [Tang’s instructions](https://github.com/yupengtang/vesuvius-3d-ink/tree/ed4f05e5336252f7810efc821ca03fab2d207175/benchmark). Both methods were developed using labels on this manuscript. There are only six small tiles, and the two releases have different resolutions. These scores do not establish which method recovers more readable text.

## Two checks after selection

The new detector was fixed before reading either comparison. We reused the same sites to evaluate the first entry. Neither ink annotation set was used for training or for choosing the new detector. Upstream model training or the way labels were drawn could still affect these results. The two checks use different measures for different kinds of annotation.

### PHerc. 846B

[The public z11 collection](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/f27362f14f7c93902555164d56b6c1e2131c994a/PHerc0846B/z11lasagna/z11_hand_strokes_v1) contains hand-drawn ink and background, informed by prior predictions and CT. Select every fifth row and column, both with remainder two, then remove any point within 320 voxels in maximum-coordinate distance of one of the 504 possible fitting centres. This leaves 19,249 ink sites and 89,499 background sites. Each contributing crop centre is at least 193.5 voxels from the closest fitting centre in the same norm. Their combined half-widths total 184. This tests new locations on a scan present during geometry fitting.

Sample the nearest integer to each point on the normal at offsets from −6 through +6. Average thin AP equally across left, right and margin. The coordinates come from the annotations. The detector sees only raw CT and the axis direction.

| Region | First entry | Second version |
|---|---:|---:|
| Left | **0.6442** | 0.5896 |
| Right | 0.5280 | **0.6319** |
| Margin | 0.6137 | **0.6597** |
| Mean thin AP | 0.5953 | **0.6270** |

The gain concentrated in the right side and margin. Pooled thin AP increased from 0.5906 to 0.6460. A paired resampling of 102 spatial blocks with side length 256 voxels gave a middle 95% range from −0.022 to +0.099 for the mean change, using 1,600 draws. The range includes zero. On the 88,920 sites left after also excluding possible ATLAS-mini-H training and validation overlaps, the region means were 0.5382 and 0.6333.

There is a cost. Relative flank signal increased from 0.0811 to 0.1108 and the region-averaged false positive rate at the first threshold reaching 80% sensitivity rose from 0.2270 to 0.2917. Joint AP was essentially flat at 0.8006 and 0.8002. These tests do not establish that localization improves everywhere.

### PHerc. 1451

We used [GreenTomato5’s full-height strip](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips/tree/b0321ee0df53306d23c81b42a6119e338f529cf2/PHerc1451). This manuscript is absent from the new field and Argus training manifests. Use all eleven complete painted character boxes. Within each box, sample every second labelled pixel in both dimensions and require a valid four-corner surface cell. Use **both classes** within each box. The evaluator interpolates from the eight surrounding voxels after all crop predictions have been combined and quantized. The [sampling implementation](evaluation/control_data.py) follows the local surface and normal conventions of [Yupeng Tang’s benchmark](https://github.com/yupengtang/vesuvius-3d-ink/tree/ed4f05e5336252f7810efc821ca03fab2d207175/benchmark).

Report receiver operating characteristic area (AUC) per box, then average the boxes equally. This asks whether an ink point ranks above a blank point from the same box. Exact ties count as half a win. There are 735,107 labelled positions in this densely sampled test. At 410 of them no usable normal could be estimated, so every offset evaluates the centre position. The evaluator also repeats the comparison after excluding these sites. The boxes are close together. Even eleven independent boxes would be a small sample.

| Detector | Point AUC | AUC within ±2 | AUC within ±4 | Relative flank signal |
|---|---:|---:|---:|---:|
| First entry | 0.6310 | 0.6751 | 0.6904 | 0.2672 |
| Second version | 0.6971 | 0.7240 | 0.7408 | 0.2484 |

The ±2 result improved in **10 of 11** boxes, with a mean increase of 0.0490 and one decline of 0.0084. Dropping sites without a normal gave 0.6750 and 0.7239. The middle 95% of 5,000 paired resamples by box gave differences from +0.026 to +0.073. This describes variation across the observed boxes. It does not quantify transfer across manuscripts.

An earlier, less localized detector achieved 0.7402 AUC within ±2 on this check, along with a flank ratio of 0.7920. This illustrates why a favorable ranking on one surface alone need not indicate a useful three-dimensional ink volume. The choice of submitted weights and settings predates both of these extra tests.

### Reproduce the two additional tests

From `recto`, use the same installation and additional evaluation requirements as above. The check-only commands download the public labels, validate the exact inputs and derive the test sites without loading a model. The larger label archive is 3.45 GB and the extracted planes occupy a further 3.5 GB. Use a machine with at least 16 GB of available system memory and a CUDA environment for prediction. Each run writes a separate `result.json` file. The last two commands use 873 and 885 overlapping native CT crops respectively. These tests cover additional manuscripts outside the list of thirteen prize scans.

```bash
python evaluation/test_controls.py
python evaluation/controls.py --scroll 0846B --work check --fetch-references --check-only
python evaluation/controls.py --scroll 1451 --work check --fetch-references --check-only
python evaluation/controls.py --scroll 0846B --work check --volume public
python evaluation/controls.py --scroll 1451 --work check --volume public
```

## Relationship to the competition

The comparisons use public points during development or verification. A high rank at these points cannot demonstrate the number of consecutive readable letters or the number of scrolls on which such letters can be recovered. The [official evaluation](https://scrollprize.org/prizes#3d-ink-detection-prize) judges readable text on reserved data. In particular, thin slabs, breaks, close contacts and poorly estimated local normals can all lead to missing or displaced strokes.
