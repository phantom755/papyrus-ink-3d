# Rebuild the geometry model

The inference checkpoint is included in [weights/field.npz](weights/field.npz). Rebuilding is optional. This experiment learns a surface position from CT and public surface traces. We keep the published ink readers and the M7 surface model fixed. The geometry network starts from random weights, receives no pretrained features and sees no ink annotations.

## Inputs

Use the environment in the [runner instructions](README.md) with the additional packages below. Run from `recto/` with Python assertions enabled. The first check works offline. Reserve at least 65 GB of free space for the subsequent downloads and generated data, plus room for the environment. The scripts cache downloads in the training folder.

```bash
python -m pip install -r training/requirements.txt
python training/make_geometry.py --check-only
python training/make_geometry.py
python training/ct_inputs.py
python training/fit2.py
```

1. [make_geometry.py](training/make_geometry.py) checks the [locations](training/locations.csv) and manuscript split. It verifies 18 Parquet shards pinned in [atlas.json](training/atlas.json), reads the listed traces and generates tangent frames and depth targets. To reuse a complete local cache, point `--atlas` at its directory and add `--offline`. The candidate whose projection fails is retained in the coordinate list and excluded from both arrays. Compare the printed projection digests to the pinned digests. Check NumPy and SciPy versions if they differ.
2. [ct_inputs.py](training/ct_inputs.py) checks the level-zero chunk inventory against [ct-index.json](training/ct-index.json) and makes the raw 112³ uint8 patches. It writes `training/dataset.json` and the input arrays under `training/set/`. There are 5,053 fitting and 192 validation patches. The original CT chunk downloads are about 38 GB and the raw arrays about 7.4 GB. A bounded crop alone is used for each training example.
3. [fit2.py](training/fit2.py) loads these arrays onto one CUDA device, fits four candidate networks and writes one checkpoint per configuration under `training/`. This is the original experiment, including its seeds, augmentation schedule and model comparison. Use a GPU with memory comparable to the original 32 GB RTX 5090. Starting the script again starts a fresh fit. Keep any earlier fitted models elsewhere before repeating.
4. Read the selected name and each candidate's `best_step` and `selection` in `training/result.json`. Validation averages 60% of the fraction within one voxel and 40% of the fraction within two voxels, with equal weight per validation manuscript. These are geometry measurements. They do not measure text recognition.

## Reference run

The selected network was `field` at 28,000 steps. It has 2,342,153 parameters. The selection statistic was 0.846275. The separate resampling check on those validation manuscripts gave mean absolute error 0.686 voxel and a fraction within two voxels of 0.933. The validation data informed selection. An independent check of ink localization is described in [the evaluation](EVALUATION.md).

Differences in CUDA kernels, PyTorch and numerical libraries can affect optimization. Use the included checkpoint for the precise submitted predictor. The training script writes its own copy. To evaluate a rebuilt network of the same architecture in a separate checkout, substitute its `field.npz` in `weights/` and update `DEPTH_SHA` in [predictor.py](runner/predictor.py) with its verified SHA-256. This changes the model identity. Start a separate output directory.

[Training volumes, coordinates, sources and licenses](PROVENANCE.md)
