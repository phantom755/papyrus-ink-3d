# Data and training record

## Restrictions

This method keeps fitting separate from reading. New model weights were initialized at random. They use geometry from [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f) and the corresponding public CT. The training code checks the exact dataset revision, the permitted-patch flag and a list of non-target source scans. No scan or reconstruction of any of the thirteen evaluation manuscripts was used to fit these weights. All manuscript-specific information at inference is limited to the CT cube and a direction derived from the allowed scroll axis. The detector uses no stored mesh.

The repository contains instructions and code to obtain the data. The underlying CT and surface annotations remain available from their original providers.

## New geometry supervision

[Training locations](training/locations.csv) lists every candidate, in order. Each row has the manuscript, ATLAS ID, shard number, centre and six bounds in full-resolution **XYZ** voxels. Starts are inclusive, stops exclusive. For each manuscript the exact original scan URL, shape in ZYX and per-chunk SHA-256 are in [the CT index](training/ct-index.json). Raw CT samples come from level zero. A training window measures 112 voxels per side. A larger context in a source download is discarded before fitting.

| Role | Manuscript and number of patches | Total |
|---|---|---:|
| Training | 0009B (189), 0139 (1,178), 0175A (1,323), 0175B (100), 0306B (1,131), 0490A (9), 0490B (38), 0846A (581), 0846B (504) | 5,053 |
| Validation and checkpoint selection | 0483A (60), 0483B (22), 0814 (110) | 192 |

One additional PHerc. 175B candidate, `PHerc0175B-x07819-y04976-z04061`, was rejected during projection because the target grid was insufficient. It is marked `used=no`. To verify the exact split, run `python training/make_geometry.py --check-only`. The public projections can be rebuilt using [the pinned shard checksums](training/atlas.json). The programs require normal Python mode with assertions enabled.

For each trace we sample its central 81 × 81 grid of points, estimate a tangent plane, project into that plane, and discard triangles spanning missing or folded sheet. The resulting 64 × 64 depth targets contain unknown values where a reliable surface cannot be obtained. Unknown observations never serve as negatives. We provide no ink labels to the geometry models. All patches from a given source scan retain the same role.

## Off-the-shelf reader

We use the published [Argus V3](https://huggingface.co/ruiconte/argus-v3/tree/dc8eaad65adda3722a8c57d93fb5cb98811e845b) unchanged. SHA-256 is `2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3`. Its [model card](https://huggingface.co/ruiconte/argus-v3/blob/dc8eaad65adda3722a8c57d93fb5cb98811e845b/README.md) and [training code](https://github.com/ruiconte/ink-swarm) describe four fine-tunes of [Reader V3](https://huggingface.co/domenicor046/reader-v3), a checkpoint specifically allowed by the [competition rules](https://scrollprize.org/prizes#3d-ink-detection-prize).

[Reader training regions](upstream/reader-regions.csv) is a conservative list of 99 public source regions including the parent network. It was compiled by [Yupeng Tang](https://github.com/yupengtang/vesuvius-3d-ink/blob/ed4f05e5336252f7810efc821ca03fab2d207175/training_regions.csv) and is included without changes under the [MIT license](licenses/LICENCE-Tang). Its coordinate columns preserve the upstream convention. The full region bounds are a superset of the sampled training tiles. We cannot identify the exact random subset used by each upstream training run.

* All 70 native surface-volume paths in the reader table match the [original label manifest](https://huggingface.co/datasets/domenicor046/reader-v2-labels/blob/112fe71eb71bcd382a793f61bb53ab4b18313b47/manifest.csv), checked by path to account for short segment aliases. Argus used a random portion of each training corpus.
* One Argus run also used converted 2.4 µm renders from PHerc. 139, 1667, Paris 4 and 814. The 24 source regions and five additional native regions of the parent reader are included in the table. See [the upstream provenance notes](https://github.com/yupengtang/vesuvius-3d-ink/blob/ed4f05e5336252f7810efc821ca03fab2d207175/TRAINING_DATA.md).
* All 99 rows are on eight non-target manuscripts. No weights from a later all-scroll reader were used.

## Reader V4 and M7

The competition [expressly permits](https://scrollprize.org/prizes#3d-ink-detection-prize) Reader V3, Reader V4 and M7. We load the following two public checkpoints unchanged, in addition to Argus. To verify their exact revisions and SHA-256 digests see [the download script](runner/predictor.py).

* [Reader V4](https://huggingface.co/domenicor046/reader-v4/tree/56c942feb458384fc0c7848934f67f3c6d393aaf) by Domenico Russo is provided under [MIT](licenses/READER-LICENSE.txt). We checked the 99 ordered [configuration entries](upstream/reader-sources.csv) against the configuration embedded in this exact checkpoint. Every segment key, including repeat occurrences, has a corresponding row in [reader-regions.csv](upstream/reader-regions.csv). The eight identifiers are 0009B, 0139, 0172, 0343P, 0500P2, 0814, 1667 and Paris4. An individual training batch may use only a fraction of its source region.
* [Surface M7](https://huggingface.co/scrollprize/surface_m7_nnunet/tree/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20) by Tony Li, OzanM., Yiheng Wang and PaulG. is distributed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). We use fold 0, `checkpoint_best.pth`. The [release notes](https://huggingface.co/scrollprize/surface_m7_nnunet/blob/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/README.md) describe 786 training volumes. The authors do not provide all 786 source boxes in original-scan coordinates. We rely on the organizers’ explicit permission for this checkpoint. No surface fine-tuning is performed.

## Evaluation only

We compared detector settings using public ink marks from PHerc. 841 and PHerc. 1447. PHerc. 841 also provided 130 separate geometry checks. Neither scan contributed to fitting or selecting the learned field checkpoint. We selected the complete detector on these two manuscripts and then measured it in two more areas. The [evaluation](EVALUATION.md) describes the checks. In each benchmark, geometry selects the output positions to score. The detector receives the same raw inputs used at inference.

* [vincentl065’s z11 hand strokes](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/f27362f14f7c93902555164d56b6c1e2131c994a/PHerc0846B/z11lasagna/z11_hand_strokes_v1), under CC BY-NC 4.0, supply labels on PHerc. 846B. This manuscript also provided geometry training at other positions. The test excludes all locations within 320 voxels in maximum-coordinate distance of any of our 504 candidate training centres.
* [GreenTomato5’s strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips/tree/b0321ee0df53306d23c81b42a6119e338f529cf2/PHerc1451) supply the eleven boxes evaluated on PHerc. 1451. The annotation license is MIT. Data from the CT archive retain the archive’s terms. Use the [evaluation inventory](evaluation/controls.json) for exact URLs, byte counts and checksums.
* The [PHerc. 1451 axis](evaluation/umb_PHerc1451.json) comes from [Yupeng Tang’s benchmark](https://github.com/yupengtang/vesuvius-3d-ink/blob/ed4f05e5336252f7810efc821ca03fab2d207175/benchmark/umb_PHerc1451.json). The [PHerc. 846B centreline](evaluation/umb_PHerc0846B.json) is a coarse estimate from the original CT. For each eight-slice slab at level 5, take a maximum projection and select locations above 8. Retain slabs with at least 1,700 locations. Average the 1st and 99th percentiles of each lateral coordinate, convert voxel centres to level zero and extend the first and last z values to the ends of the volume. Both axes retain [CC BY-NC 4.0](licenses/LICENCE-axis.md).

## Credits and licenses

* CT scans courtesy of G. Angelotti and colleagues, *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. See [the scan archive, attribution and license information](https://scrollprize.org/data). The new trained weights are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
* [Qualzz20](https://huggingface.co/Qualzz20) provided ATLAS-15k under MIT. [ruiconte](https://huggingface.co/ruiconte) provided Argus V3 under MIT. The Reader architecture derives from [DomRusso2’s Reader V3](https://github.com/DomRusso2/reader-v3).
* The lift solver, normal estimation and histogram normalization in `runner/camera.py` are adapted from [Yupeng Tang’s implementation](https://github.com/yupengtang/vesuvius-3d-ink/blob/ed4f05e5336252f7810efc821ca03fab2d207175/ink3d_lift.py), under [MIT](licenses/LICENCE-Tang). CUDA eigensolves are split into smaller batches. The [axis files](upstream/umbilicus) are covered separately by [their original terms](licenses/LICENCE-axis.md).
* Competition scans and the underlying data retain their licenses. MIT covers the original source code in this release.
