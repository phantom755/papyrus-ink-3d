# Where the second surface estimate comes from

The purpose of a second estimate is to recover parts of the writing surface that disappear when two compressed sheets join in M7. A false continuation can carry one stroke onto two leaves. The second estimate therefore uses another way to find neighbors as well as another set of weights.

## Checkpoints and source

[Alex Sychov’s restricted release](https://github.com/AlexanderSychev2005/atlas-mini-h-allowed/tree/74d49df3d3d7ece5c088e7b536e5d89a8ce7d66d) supplies the [fine-tuned tensors](https://huggingface.co/AlexSychovUN/atlas-mini-h-allowed/tree/0a1df90a37f9c93fb75cebde00498dd961ba8b25) under MIT. Its training procedure is in [train_clean.py](https://github.com/AlexanderSychev2005/atlas-mini-h-allowed/blob/74d49df3d3d7ece5c088e7b536e5d89a8ce7d66d/surface/train_clean.py). The [model card](https://huggingface.co/AlexSychovUN/atlas-mini-h-allowed) describes 24,000 steps with a frozen encoder and 16,000 with its last four blocks unfrozen. The geometry labels come from [ATLAS-15k at fabd0c5](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), restricted to the 12,868 patches marked allowed. The CT source is the [Vesuvius Challenge open data](https://scrollprize.org/data).

This entry loads only the allowed fine-tuned tensors. It **excludes the all-patch ATLAS-mini-H weights**. The architecture code comes from [Qualzz, ATLAS-mini-H](https://github.com/Qualzz/atlas-mini-h/tree/ec22f3bf586d5ba2ee50904493a827fdf25771bf) under MIT. [auxiliary.py](../papyrus_ink/auxiliary.py) constructs the encoder directly, loads the teacher tensors from [DINOvol step 781000](https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000/tree/b84d07080a77ae12a76df6bd3e5a46a6e302b0ae), then verifies the exact set of override keys. It never calls a remote auto-loader. Inference uses a 192³ field in one forward pass. The upstream training windows are 128³.

The [3D prize rules](https://scrollprize.org/prizes#3d-ink-detection-prize) specifically allow the challenge's DINOvol checkpoints and the restricted ATLAS-15k release. The public DINOvol checkpoint page did not specify a separate weights license when checked. This project relies on the explicit challenge provision, links to the publisher, and grants no rights to those weights. The code license of this repository applies only to our own code.

## Reproduce the coordinate audit

Run `python assemble.py --download --report assembly.json` in a clean checkout after installing the dependencies. The script fetches the [complete native window list](https://raw.githubusercontent.com/AlexanderSychev2005/atlas-mini-h-allowed/74d49df3d3d7ece5c088e7b536e5d89a8ce7d66d/results/windows.json) into `weights/mini/windows.json`. Each row names the scroll, scan URL, split, and low corner **in X, Y, Z order**. The half-open CT box runs from `low` to `low + (128,128,128)`. This is the coordinate inventory for the restricted surface training stage performed upstream.

[The audit](../papyrus_ink/audit.py) checks the file's SHA-256, the 16,498 training and 600 validation records, and the 28 distinct scan identifiers. For each of the 13 prize volumes it requires the exact [level-zero URL and native dimensions](volumes.json). An alternative scan of one of these scrolls fails the check. There are 8,075 training and 297 validation boxes on these volumes. Each end below includes eight additional voxels for the annotation neighborhood. The reserved start is `floor(2 × Z / 3)`. The two columns use exclusive ends on the left and inclusive starts on the right.

| PHerc. | Largest used Z end, with margin | Reserved Z start |
| --- | ---: | ---: |
| 0125 | 13,832 | 13,893 |
| 0191 | 10,888 | 12,651 |
| 0211 | 9,352 | 12,944 |
| 0257 | 12,424 | 12,581 |
| 0268 | 4,232 | 9,888 |
| 0358 | 9,736 | 9,829 |
| 0800 | 16,136 | 16,198 |
| 0813 | 11,144 | 11,328 |
| 0826 | 11,272 | 11,280 |
| 1203 | 12,552 | 12,651 |
| 1218 | 15,496 | 15,498 |
| 1447 | 16,008 | 16,198 |
| 1545 | 13,960 | 13,974 |

The closest approach is two voxels on PHerc. 1218. These checks establish the bounds of the published manifest. They cannot certify unreported training activity. For sensitivity to training overlap on **development** scans, the benchmarks separately exclude every sample whose inference cubes could intersect these upstream boxes, including the eight-voxel margin.

## Acknowledgments

This research uses DINO Materials. In particular, the pinned [DINOvol implementation](https://github.com/ScrollPrize/villa/tree/f05d1c52784fff342df1ce7dd9d35b397fac2e0e/dinovol) includes three-dimensional rotary position encoding derived from DINOv3 by Meta Platforms, Inc. and affiliates. DINOv2 and Dynamic Network Architectures also contribute code. [The upstream notices](https://github.com/ScrollPrize/villa/blob/f05d1c52784fff342df1ce7dd9d35b397fac2e0e/dinovol/THIRD_PARTY_NOTICES.md) describe each source and modification. The assembly step obtains the associated MIT, Apache 2.0 and DINOv3 license files with the exact source files in [auxiliary.json](../papyrus_ink/auxiliary.json). No third-party source tree or model checkpoint is mirrored here.
