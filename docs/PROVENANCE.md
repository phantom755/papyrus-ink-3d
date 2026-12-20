# Model and data provenance

This release fits **zero new parameters**. Its reproducible construction step is [assemble.py](../assemble.py). It checks every model file and rebuilds the networks from the released tensors. There is no supervised, self-supervised, pseudo-label or distillation pass. The final network never reads reference labels or a pre-existing segmentation.

## Training regions for this submission

| Training stage | Volumes | Native Z, Y, X bounds | New examples |
| --- | --- | --- | ---: |
| New training or fine-tuning | None | Empty set | 0 |

M7, Reader V3 and Reader V4 are named in the [3D Ink Detection Prize rules](https://scrollprize.org/prizes#3d-ink-detection-prize). The second surface pathway uses the permitted DINOvol backbone with a restricted ATLAS-15k fine-tune. [SURFACE.md](SURFACE.md) gives links to those weights, source, training recipe and the exact coordinate list for all 17,098 published windows. That document also describes the reserved-region audit and the limits of the upstream license information. This entry relies on the challenge's specific permissions for the named pretrained models. We did not independently retrain them.

## Frozen public components

[checkpoints.json](../papyrus_ink/checkpoints.json) lists M7 and the readers. It includes full commit IDs, sizes and SHA-256 digests. [weights.py](../papyrus_ink/weights.py) obtains the exact releases. These three files total 1,097,236,667 bytes. The two additional checkpoints in [auxiliary.json](../papyrus_ink/auxiliary.json) bring the total to 3,773,351,690 bytes.

| Component | Public weights | Source and terms |
| --- | --- | --- |
| Surface M7, fold 0, best checkpoint | [checkpoint_best.pth](https://huggingface.co/scrollprize/surface_m7_nnunet/resolve/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/fold_0/checkpoint_best.pth) | [Model card](https://huggingface.co/scrollprize/surface_m7_nnunet) · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| Reader V3 | [reader-v3.pth](https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth) | [Domenico Russo, Reader V3](https://github.com/DomRusso2/reader-v3) · [MIT](READER-LICENSE.txt) |
| Reader V4 | [reader-v4.pth](https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth) | [Domenico Russo, Reader V4](https://github.com/DomRusso2/reader-v4) · [MIT](READER-LICENSE.txt) |

Credit for the M7 surface checkpoint goes to Tony Li, OzanM., Yiheng Wang and PaulG. See their [winning Kaggle solution](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su) and the [Vesuvius Challenge release](https://huggingface.co/scrollprize/surface_m7_nnunet). Its model card describes 786 training volumes in `Dataset100_VesuviusSurface`. The release does not give a full per-crop map to source coordinates. The [public surface label collection](https://huggingface.co/buckets/scrollprize/datasets/tree/surfaces/kaggle) is useful context. It is a separate distribution and is not claimed to be the exact list of 786 examples.

[reader-sources.csv](reader-sources.csv) gives the 99 configured segment entries in each of the Reader V3 and V4 checkpoints. The assembly script compares both embedded configurations against this file. Each row names the scan family, segment and physical segment key as recorded by the author. Multiple representations of the same segment may occur. These configuration rows are not a complete per-iteration training history. The eight configured identifiers are 0009B, 0139, 0172, 0343P, 0500P2, 0814, 1667 and Paris4. None is a target identifier in the 13-scroll 3D evaluation list.

## Data used for evaluation and design

- PHerc. 1447, scan `20250521151220`, native level 0 at 8.640 µm. A fixed pilot compared surface grouping, polarity, input sizes and reader offsets using published w058 and w060 masks. [development-centres.txt](development-centres.txt) gives the distinct pilot centers in native Z, Y, X voxel coordinates. A conservative 256-voxel box around each center is used to exclude overlap for the separate score.
- The evaluation harness reads the original [Vesuvius CT scan](https://github.com/ScrollPrize/open-data) and [Youssef Nader's published PHerc. 1447 masks and geometry](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317). The latter are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [reference-files.json](reference-files.json) pins the files used by the scoring procedure. The supplied normals and masks identify which native predictions to measure. They never enter the predictor.
- PHerc. 0841, scan `20250821151531`, level 0 at 9.366 µm. Six public windows on three [published annotated segments](https://github.com/ScrollPrize/villa/pull/2877) were used to compare component combinations and tune suppression of duplicate responses. [The benchmark file list](reference-0841.json) fixes the scoring inputs. These are development results. They are unsuitable for estimating unseen-scroll performance without further validation.
- PHerc. 0211, scan `20250821151803`, level 0 at 9.362 µm. Previously released surface geometry and Reader projections provide a compatibility check. These predictions are model outputs, so agreement with them cannot establish the presence of ink.
- The model uses the same constants on every volume. There are no per-scroll weights, per-scan threshold tables, hand labels, image templates, absolute coordinates or unwrapping inputs in the inference module.

## Licensing and data handling

The [MIT license](../LICENSE) applies to original code here. Upstream tools, weights and datasets remain subject to their own terms. Check the [Vesuvius data terms](https://dl.ash2txt.org/LICENSE.txt) before obtaining scan data. No scan blocks, individual annotations, new text or private projections are redistributed in this repository. The benchmarking instructions download data directly from its publishers into the user's local working directory.

## Scan credits

Data used in the preparation of this article were obtained from the EduceLab-Scrolls dataset.

* Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). arXiv.
* Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. [Vesuvius Challenge - CT Scans of Herculaneum Papyri](https://scrollprize.org/data). Vesuvius Challenge.

This is an individual submission developed with OpenAI Codex. Codex implemented the pipeline, ran the experiments and drafted the documentation at the submitter’s request. The pretrained weights and reference masks are credited to their respective authors. No new human transcription or papyrological review is claimed.
