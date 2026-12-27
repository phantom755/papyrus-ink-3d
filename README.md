# Papyrus Ink 3D

This is my entry for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize). It takes a CT scan and estimates the ink response at each voxel. The **current version is in [`recto/`](recto/README.md)**. Please use this version for evaluation.

[Run on a volume or z range](recto/README.md) · [Results and limitations](recto/EVALUATION.md) · [Training regions and sources](recto/PROVENANCE.md) · [Rebuild the depth model](recto/TRAINING.md)

## What changed

A score can look promising on the surface and still spread onto a neighboring sheet. The new detector learns where a sheet is likely to be within a stack of CT planes. It combines that estimate with M7, reads the same local layers with Argus V3 and Reader V4, and assigns scores back to the input voxels. A model call receives one **256 × 256 × 256** crop and an outward direction from the umbilicus. The same settings apply to every scan.

On two public development manuscripts, average precision in a five-voxel slab improved from **0.667 to 0.739** on PHerc. 841 and from **0.702 to 0.726** on PHerc. 1447. Both also had less relative signal six voxels away. We tried many settings on these areas.

After fixing the detector, we tested two more manuscripts. It ranked ink ahead of background more often within two voxels of the reference sheet in **10 of 11** annotated boxes on PHerc. 1451. On PHerc. 846B the mean of the three average precision scores improved, but one of three areas regressed and false positives increased at 80% sensitivity. [The evaluation](recto/EVALUATION.md) describes the selection process and limitations. These checks measure agreement with existing labels. Only a reading of the text can establish legibility.

## Running the detector

Begin with the [installation and smoke test](recto/README.md#quick-start). The new checkpoint is [in the repository](recto/weights/field.npz). The setup command downloads and verifies three public checkpoints. After setup, the following example predicts the upper third of the original PHerc. 211 scan from a local Zarr store.

```bash
cd recto
python runner/infer.py --scroll 0211 --volume /data/scan.zarr \
  --z 12944:19416 --output /results/211-upper.zarr
```

Use `--plan` to see the size before running, and `--resume` to verify and continue an interrupted run. The output is a Zarr v2 group with scores in `0`, aligned to the original Z,Y,X coordinates. Higher values indicate more ink response. For projection onto the recto, I suggest the maximum over **±2 native voxels**, sampling at one-voxel intervals along the normal.

## Reproducing the original version

The December 20 code and its [original instructions](README-v1.md) remain available at the root. You can also use [the exact original commit](https://github.com/phantom755/papyrus-ink-3d/tree/d84a604ee971cad4da5df2323e220b5a47653a39). The versions have different dependencies, checkpoints and command lines. Set up one version per environment and keep their outputs separate.

## License

The original code is released under [MIT](LICENSE). The new field weights use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [data record](recto/PROVENANCE.md) identifies the sources and terms for third-party materials. Developed with OpenAI Codex.
