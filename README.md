# Papyrus Ink 3D

**Where is the ink in a CT scan?** This program takes a raw cube, estimates the writing surfaces inside it, reads each surface and places the scores back in the original voxel grid. The output is a 3D volume that you can project onto a mesh later.

This is an individual entry for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize). It contains source code, links and checksums for every checkpoint, the full model construction procedure, a whole-volume inference command and reproducible development comparisons. It makes no claim to a new reading.

[Install and run](docs/INFERENCE.md) · [Method](docs/METHOD.md) · [Validation](docs/VALIDATION.md) · [Weights and training data](docs/PROVENANCE.md) · [Coordinate audit](docs/SURFACE.md)

## The issue at a sheet contact

Two compressed leaves can look like one. A conservative detector can miss strokes. A more permissive one can paint the same response at several depths. This method estimates the geometry twice inside a single cube. The first pass grows connected regions from strong M7 seeds. The second pass traces peaks in a separate ATLAS prediction. Its tracer rejects any merge that would visit one ray twice.

Both pathways fit small surfaces and sample the original CT for Reader V3 and Reader V4. The final step reduces the influence of a second response near an existing peak, taking account of how far each voxel lies from the fitted surface. This is a fixed ensemble with new geometry and scoring logic. No additional weights were trained.

## What the model uses

| Property | Setting |
| --- | --- |
| Input | One native 192 × 192 × 192 unsigned 8-bit CT cube, in Z, Y, X order |
| Context | 32 voxels per side, all inside the cube |
| Predicted region | Central 128³ core, at native pitch |
| Inference dependencies | Five pinned public checkpoints and fixed code. No furnished surface, umbilicus, other crop or scan identifier |
| Output | Level-zero Zarr v2 score volume, one byte per voxel, with completion markers |
| Rendering suggestion | Maximum over ±4 native voxels around the recto. Also check ±2 for nearby sheets |
| Operating point | Identical weights, offsets, score rules, tiling and batch size 4 across scans |

The [callable](papyrus_ink/crop.py) returns a 192³ float array with the context border zeroed. The [tiler](papyrus_ink/stream.py) writes only each core. The input side is under 1.81 mm at 9.4 µm. The CLI rejects spacing that would exceed the 2.5 mm limit.

## Run it

Use Python 3.12 and Rust with a native linker. Install a matched PyTorch and torchvision build for your accelerator first. Review the [upstream terms](docs/PROVENANCE.md) and follow the [environment guide](docs/INFERENCE.md). From the root directory run the following commands.

```sh
python -m pip install -r requirements.txt
python -m papyrus_ink.trace
python -m unittest discover -s tests
python assemble.py --download --report assembly.json
```

[assemble.py](assemble.py) verifies 3.77 GB of published weights, pinned source files, both reader configurations and the coordinates of the restricted surface stage. The complete list of new training regions is empty. [SURFACE.md](docs/SURFACE.md) links to the upstream window coordinates and explains the reserved-volume checks. The exact weights are in the [primary manifest](papyrus_ink/checkpoints.json) and [auxiliary manifest](papyrus_ink/auxiliary.json).

For a small real-data check use `python example.py --public-ct --work work/example` after reviewing the [scan terms](https://dl.ash2txt.org/LICENSE.txt). To run on a complete local scan, supply the true isotropic pitch in micrometers. These examples are for a 9.366 µm scan. The first requests an interval. The second evaluates the whole volume.

```sh
python -m papyrus_ink scan.zarr interval.zarr --voxel-um 9.366 --z 14592 14720
python -m papyrus_ink scan.zarr entire.zarr --voxel-um 9.366
```

Start small. A full volume can require many GPU days. The [run guide](docs/INFERENCE.md) shows how to limit all three axes, resume a job and divide a volume across multiple workers. The [package guide](papyrus_ink/README.md) shows how to call the model from Python.

## Evidence on public annotations

![Scores from four methods across two development scrolls](docs/comparison.svg)

The [validation report](docs/VALIDATION.md) covers three segments of PHerc. 0841 and two windings of PHerc. 1447. The annotations and reference meshes enter only at scoring time. Use `python report.py` for the measured values without downloading any scans. The [CSV](docs/results.csv) also includes the stricter spatial exclusions.

On PHerc. 0841, the mean fraction of supported points rose from 59.9% for the first pathway to 90.8% for the combined model. The simple mean ranked positives slightly better by ROC AUC. Fusion improved average precision and kept the strongest responses narrower. Broad peaks in the top tenth fell from 48.2% with simple averaging to 4.9% with fusion.

PHerc. 1447 showed a similar tradeoff across 1,772,261 points. Fusion increased mean ROC AUC from 0.7490 for M7 alone to 0.7965. The simple mean scored 0.7983, with 69.8% broad peaks compared with 5.2% for fusion. Among positions outside both exclusion zones, the corresponding broad fractions were 65.1% and 5.1%.

These are development comparisons. Positions on one sheet are correlated, and projected annotations have registration errors. A strong response can still be a fiber or a damaged edge. Two nearby layers can both enter one reader stack. Only the prize evaluators can establish how much legible text this recovers on the reserved scans.

## Credits and reuse

The [MIT license](LICENSE) covers original code here. Upstream model, software and scan terms remain in force. We credit the M7 team, Domenico Russo, the DINO authors at Meta, the ScrollPrize DINOvol team, Qualzz, Alex Sychov, Youssef Nader, the PHerc. 0841 annotation and benchmark contributors, and the Vesuvius Challenge community. See [provenance and scan citations](docs/PROVENANCE.md) for individual sources, model terms and the scope of the challenge's pretrained-model exceptions.

Developed with OpenAI Codex. All reference images and example CT blocks are obtained directly from the original data providers by the user. This repository contains no CT excerpts, individual annotation images or new text.
