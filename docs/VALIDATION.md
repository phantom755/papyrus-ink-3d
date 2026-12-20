# How we evaluated the model

The experiment asks three questions. Does a second surface estimate recover more marked positions? Do scores distinguish marked from unmarked material? Does the gain come with a strong response spread across more of the depth axis?

The measurements describe **development data**. PHerc. 1447 informed geometry and reader settings. PHerc. 0841 informed fusion. The reference masks describe apparent ink on particular projections. They cannot adjudicate a reading, identify chemical ink or measure performance in the prize's reserved regions. No model weights were updated.

## Reproduce the comparison

For an offline summary of the existing [0841](comparison-0841.json) and [1447](comparison-1447.json) runs, use Python 3.12. No external packages or network access are needed for this step.

```sh
python report.py --out work/report
```

This prints the group means and writes [results.csv](results.csv) and [comparison.svg](comparison.svg). Counts are summed. Each other entry in a mean row is an equal-weight average over the three segments or two windings of that scroll. No cross-scroll average is reported.

For new predictions, start with [model assembly](INFERENCE.md). Read the [terms and provenance](PROVENANCE.md). Use a new working directory for each model revision or change of settings. These commands cache the references, native CT chunks and predictions. Budget tens of GB for the cache and expect a long GPU run. They contact the original data publishers. The private HTML pages are optional. Keep them on your own computer.

```sh
python compare.py --scroll 0841 --public-ct --work work --gallery work/0841.html
python compare.py --scroll 1447 --public-ct --work work --gallery work/1447.html
python report.py work/0841/comparison.json work/1447/comparison.json --out work/new-report
```

To run offline replace `--public-ct` with `--source PATH --references DIR`. Supply an unmodified local scan and a directory with the exact relative file names in the corresponding [0841](reference-0841.json) or [1447](reference-files.json) manifest. Both procedures verify the reference hashes. The scoring files and downloaded CT are separate from the weight directory. Never reuse a prediction cache with another model or another input.

[benchmark.py](../benchmark.py) and [benchmark841.py](../benchmark841.py) provide separate checks using only the final model output. The former also reports radius three. The latter includes radius two. Supply `--work work/final1447 --public-ct` and `--work work/final0841 --public-ct` respectively. These additional runs repeat inference if you already ran `compare.py`.

## Measuring a fixed model

Every method operates on the same native 192³ inputs and writes byte predictions to the same 128³ central cores. A block's output is indexed by its location in the full volume. Reference surfaces are used to enumerate the necessary blocks, and then to sample and assess the finished predictions. The model sees only voxels, never reference coordinates, masks or normals. See [the crop callable](../papyrus_ink/crop.py) and [the comparison program](../compare.py).

1. **M7** uses the confident components, local refitting and two readers of the first pathway.
2. **ATLAS** uses the second surface predictor, ridge tracer and the same two readers.
3. **Simple mean** passes through a single positive score and averages two positive scores. A double zero stays zero.
4. **Fusion** uses the released distance taper and neighborhood rule. See [the method](METHOD.md).

The development run cached each surface field and each reader pathway separately. We reconstructed the four variants from these caches, compared every fused core to a separately stored output, and checked the score reports. The released comparison script runs the two branches together in one model call per nonconstant cube. A separate full CLI check on the PHerc. 0841 block at Z, Y, X = (14656, 4032, 3520) matched all 2,097,152 output bytes from the cached pipeline, with 993,248 nonzero scores. Bit-for-bit agreement across other platforms and library versions is not assumed.

### Reference positions

- **PHerc. 0841** uses 224 distinct cores at 9.366 µm. Six fixed 104 × 104 windows in three segments follow the [paired-grid benchmark proposal](https://github.com/ScrollPrize/villa/pull/2877). We intersect the published supervision and validation masks and require finite localized coordinates and normals. Annotations come from the 2.403 µm grid. A center-preserving ratio of the two grid sizes maps those grid points to the 9.366 µm scan. Only this coarser scan enters the model. [reference841.py](../papyrus_ink/reference841.py) lists the windows and sampling convention. Counts are 30,905, 18,750 and 10,558.
- **PHerc. 1447** uses 664 distinct cores at 8.640 µm. We take every second row and column inside the certainty masks of w058 and w060. The matching four-pixel tifxyz grid must be valid after two erosion steps. The smoothed grid supplies normal directions. The unsmoothed coordinates are interpolated at the label locations. [evaluation.py](../papyrus_ink/evaluation.py) implements both this construction and the common scoring procedure.

A label above 127 counts as marked. Each sample uses integer offsets along the reference normal, rounded to the nearest CT voxel. There can be repeated voxels at oblique angles. Take the largest score in ±4 voxels for PHerc. 0841 or ±5 for PHerc. 1447. Locations without support retain a zero score. Smaller slabs and secondary statistics are included in the JSON records.

### Spatial exclusions

The [surface training manifest](SURFACE.md) includes 128³ windows on both scans. To check sensitivity to overlap, remove a point if **any** input cube contributing to its sampled neighborhood overlaps a listed training or validation window padded by eight voxels. This uses a strict Chebyshev center distance below 168. The check covers ±4 samples for 0841 and a conservative ±6 for 1447.

On 1447 the separate pilot check uses the [65 development centers](development-centres.txt) and excludes a 256³ box at each. The distance threshold is 224. The strictest 1447 selection applies both tests. A point that survives these exclusions can still be highly correlated with development data. The checks cover published windows and recorded pilot locations. They cannot rule out unreported overlap in upstream training.

### Metrics

- **ROC AUC** measures the ranking of marked and unmarked locations. A tie contributes half. **Average precision** sums precision at each distinct threshold weighted by the increase in recall. Both include unsupported positions. **Support** counts points with at least one nonzero score.
- **Broad peaks** use the highest scoring tenth within each region and variant, discarding zeros. Ties at the boundary retain the reference ordering. A profile is broad if its first and last samples at least 80% as strong as its maximum span four or more sample intervals. The samples need not form a continuous band.
- **Matched depth** uses the same marked locations with support from all four variants. We report the broad fraction again, the mean absolute offset of the peak from the reference and the share of score mass within ±2 samples. For tied maximum values we average the absolute offsets of the tied samples. Score mass is normalized per profile. These diagnostics are sensitive to registration and slab width. A small spread can still sit on the wrong sheet.
- Pixels are correlated. Individual samples are not independent trials. No confidence level or character accuracy is inferred from their number.

## PHerc. 0841

| Selection | Pathway | ROC AUC | Average precision | Support | Broad peaks |
| --- | --- | ---: | ---: | ---: | ---: |
| All 60,213 | M7 | 0.6477 | 0.5748 | 59.93% | 0.78% |
| | ATLAS | 0.7715 | 0.6633 | 87.66% | 34.90% |
| | Simple mean | 0.8003 | 0.6927 | 90.84% | 48.22% |
| | Fusion | 0.7988 | 0.6993 | 90.84% | 4.89% |
| Outside surface boxes, 37,991 | M7 | 0.5916 | 0.4780 | 60.31% | 0.95% |
| | ATLAS | 0.7301 | 0.5821 | 86.65% | 29.77% |
| | Simple mean | 0.7423 | 0.6040 | 89.40% | 37.09% |
| | Fusion | 0.7422 | 0.6090 | 89.40% | 3.74% |

Averaging gave slightly better ROC AUC than fusion. The released method had higher average precision and reduced the width of strong responses. The M7 pathway was the most concentrated, but missed a substantial fraction of locations. On the 8,786 marked positions supported by all four variants, fusion reduced mean absolute peak offset from 1.901 to 1.576 nominal samples relative to a simple mean. The matched broad fraction fell from 55.13% to 8.96%.

Published V3 and V4 projections have the advantage of a supplied, extended surface. On these same 60,213 points their mean segment ROC AUCs were about 0.868 and 0.837. Both exceed the released raw-cube result. Their values in the JSON provide context for the remaining gap. They use external geometry, so neither enters the raw-cube comparison as a candidate model.

## PHerc. 1447

| Selection | Pathway | ROC AUC | Average precision | Support | Broad peaks |
| --- | --- | ---: | ---: | ---: | ---: |
| All 1,772,261 | M7 | 0.7490 | 0.6134 | 89.58% | 0.44% |
| | ATLAS | 0.7847 | 0.6299 | 97.50% | 65.22% |
| | Simple mean | 0.7983 | 0.6432 | 98.30% | 69.77% |
| | Fusion | 0.7965 | 0.6448 | 98.30% | 5.21% |
| Outside both, 693,640 | M7 | 0.7264 | 0.5793 | 85.79% | 0.59% |
| | ATLAS | 0.7626 | 0.5863 | 96.85% | 60.03% |
| | Simple mean | 0.7817 | 0.6035 | 97.71% | 65.09% |
| | Fusion | 0.7816 | 0.6068 | 97.71% | 5.12% |

With all points included, fusion gave ROC AUC 0.8376 on w058 and 0.7554 on w060. Both exceed the corresponding M7 scores of 0.7861 and 0.7119. On the strictest selection the fused scores were 0.8422 and 0.7211. The difference between windings is greater than the difference between the two ways of combining pathways.

Across 393,452 commonly supported marked positions, the mean absolute peak offset was 2.143 samples with the simple mean and 1.895 with fusion. The matched broad fraction decreased from 77.33% to 7.65%. The primary pathway alone gave a mean offset of 1.821 on these same positions. The reduced width comes with a tradeoff. At the narrow ±2 slab, fusion had lower mean ROC AUC than simple averaging (0.7569 versus 0.7691). Radius choice matters when comparing these methods.

## Inspect the failures

Open a local `--gallery` file after the comparison. Check the marked material first, then compare depth span as well as peak score. An unsupported site differs from a low ink score. Large sections may disappear together if the initial geometry fails. Broad responses may arise from a thick fitted band, two nearby sheets, duplicate support or a misregistered evaluation surface.

No spatial smoothing or character reconstruction is applied to the comparison images. The gallery displays only the scored samples. It cannot recover an entire column from a sparse annotation mask.
