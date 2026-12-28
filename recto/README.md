# Papyrus Ink 3D, second version

This detector estimates ink **inside a raw CT cube**. It reads local curved layers, projects each response back to the scan and discounts responses away from likely papyrus. It returns scores in the scan’s original coordinates. To evaluate a manuscript, run the same detector over the desired volume and project the completed scores onto a sheet afterwards.

[Plan all 13 ranges offline](REGIONS.md) · [Optional streaming runner and December inputs](stream/README.md) · [Run on a Radeon](radeon/README.md) · [Reduce repeated crops](hybrid/README.md) · [Evaluation and limitations](EVALUATION.md) · [Training and third-party data](PROVENANCE.md) · [Rebuild the learned field](TRAINING.md) · [Original entry](../README-v1.md)

## Quick start

From the repository root, enter `recto`. All commands below use this directory. Use Python 3.12 with an NVIDIA driver compatible with CUDA 12.8. The reference tests use PyTorch 2.9.1 and an RTX 5090. Use a fresh environment. The first command is for an environment without PyTorch.

```bash
cd recto
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-deps dynamic-network-architectures==0.4.4
python runner/test_catalogue.py
python runner/predictor.py --fetch
```

The last step verifies the included field and downloads three frozen checkpoints, about 1.23 GB total. Run it once on a machine with internet access. `python runner/predictor.py` checks an existing installation offline. Pass `--weights PATH` to both programs to relocate the four files. Keep `field.npz` in that directory. Unmodified downloads and exact hashes are in [predictor.py](runner/predictor.py).

### Test an existing public volume

This example covers four 128³ output chunks on the lower part of PHerc. 211. It uses the same program as a full evaluation. The input is requested from the public CT archive.

```bash
python runner/infer.py --volume public --scroll 0211 \
  --z 8576:8832 --y 3712:3840 --x 2560:2816 \
  --output smoke.zarr --group 2
```

Run the identical command again with `--resume`. It should verify four written blocks with zero new model evaluations. To inspect that region, read only the original-coordinate slice.

```python
import zarr

g = zarr.open_group("smoke.zarr", mode="r")
assert g.attrs["complete"]
roi = g["0"][8576:8832, 3712:3840, 2560:2816]
assert roi.shape == (256, 128, 256)
print(roi.dtype, int(roi.max()))
```

### Measured cost

An RTX 5090 with PyTorch 2.9.1 and CUDA 12.8 completed the four-block example above using 18 nonempty model calls. The inference loop took 21.7 seconds with the weights already loaded. All four output blocks passed the read-back check. Repeating with `--resume --group 1` verified the four blocks without a new model call. The maximum score was 190 on that machine.

On four of those crops, measured twice after warm-up, the median model call was 1.00 second. Peak tensor allocation was 7.92 GB in that test. The measurement includes synchronization for timing the phases. A full run also needs overlap buffers, CUDA workspace and memory for storage. Allow more than the measured minimum. If memory is tight, reduce `--group`. Budget time for repeated evaluations at group boundaries and for I/O. The two most expensive operations in this test were the curved stacks and their readers (0.65 seconds) and the M7 pass (0.26 seconds).

For a realistic estimate on your hardware, use `--plan` with the intended bounds. Multiply `scheduled_before_empty_skip` by the measured per-crop time and account for empty space, I/O and startup separately. The same crop can be scheduled in adjacent memory groups. The exact set of contributions at an output location does not depend on the group size.

### Evaluate an original scan

Use `python regions.py --scroll 0211 --parts 3` to plan three separate stores offline. The [range guide](REGIONS.md) gives exact input margins, scheduling costs and sparse mirror checks for all thirteen volumes.

Use a local level-zero Zarr v2 array or its parent group. The array must have axes Z,Y,X, native pitch, original coordinates and unsigned 8-bit intensity. The [table of original scans](upstream/scrolls.tsv) specifies the shape, pitch and URI for each of the thirteen manuscripts. To stream the listed original instead of using a local store, set `--volume public`. Streaming a large region can use substantial bandwidth. Estimate the work before starting it.

```bash
# Show storage and crop bounds for the entire scan.
python runner/infer.py --scroll 0211 --volume /data/scan.zarr --plan

# Evaluate the upper third of this original scan.
python runner/infer.py --scroll 0211 --volume /data/scan.zarr \
  --z 12944:19416 --output /results/211-upper.zarr

# With adequate resources, evaluate the entire volume.
python runner/infer.py --scroll 0211 --volume /data/scan.zarr \
  --output /results/211-all.zarr
```

All ranges are half-open. An output store has full global shape and metadata in its group attributes. `papyrus.zyx` records the requested range. Only points inside that range are evaluated. Outside it the implicit fill of zero carries no information. Dataset `0` stores uint8 scores from 0 to 255, where larger values indicate a higher ink response. The scores are uncalibrated. Our preferred rendering is the maximum over five native samples along the recto normal, at the center and two voxels on each side. [Slab comparison and input coverage](REGIONS.md#evaluation-and-rendering)

Use an output directory on a local disk with room for the predicted chunks. Run one writer per output. To split a job, give each process its own directory and disjoint output bounds. Use `--stop-file FILE` and create that file to request a clean interruption. Remove it or change the stop-file path before resuming. Use the same source, program, weights, backend and bounds with `--resume`. The program uses a SQLite ledger and rereads data to detect incomplete chunks. Keep the input store unchanged.

Local downloads must include all required chunks. Use `--allow-sparse` only for an intentionally sparse local array with zero fill. Public streaming handles confirmed missing S3 keys separately from network errors. `--group` controls the number of 128-voxel blocks held along each lateral axis. Smaller groups reduce memory pressure and may repeat work at group boundaries. They leave the global crop grid fixed. `--device cpu` is intended for checks and is slow.

### Other axes

For an unlisted local scan, replace `--scroll` with `--umbilicus axis.json --voxel-um PITCH`. The JSON object must include `control_points`, a nonempty list of objects with numerical `z`, `y`, `x` in the native scan coordinate system, ordered by strictly increasing z. Use isotropic voxels. The driver rejects a pitch above 2,500 / 256 µm. Changing the pitch does not resample a volume. Never reuse an axis in the coordinates of another reconstruction.

## How a score is formed

1. **Choose a local direction.** [The volume driver](runner/volume.py) takes 256³ cubes, every 128 native voxels. Zero padding handles the outer edges. Sparse crops with fewer than 5% nonzero input voxels contribute no vote. Inside each remaining cube the dominant normal of the CT structure tensor defines a local frame. A radial vector, interpolated from the scroll axis at the cube centre, chooses its sign. The largest listed cube spans 2.397 mm.
2. **Read curved layers.** A height solver estimates a stack of locally curved surfaces without a mesh. Sample 25 CT planes along the normal. [Argus V3](PROVENANCE.md) receives a reversed 17-plane stack centred one voxel inward. Reader V4 uses a stack centred two voxels inward. Each reader averages its two reflected readings after reversing the spatial transforms. Only the Argus branch gets enhanced CT detail. It adds 1.5 times the residual from a separable 3-voxel tent smoother with missing-data normalization. The original CT determines support.
3. **Localize the response.** A small network trained on surface geometry estimates the likely depth on nine nearby planes. Combine a smoothed prediction with the original (87% and 13%) and interpolate back to native voxels. The detector compares depth evidence with a local maximum within six voxels. Surface M7 independently estimates papyrus from the original cube. A weak M7 response can receive at most half the remaining confidence from the depth model.
4. **Blend overlapping predictions.** For a voxel with valid coverage, let `A` and `B` be the two ink readings, `F` the relative depth confidence and `M` the M7 score. The [detector](runner/detector.py) forms `(0.8 A + 0.2 B)² × (M + 0.5 (1 − M) F²)`. It returns the coverage-weighted numerator and coverage separately. Multiply each by a Gaussian window (σ = 48 voxels, floor 0.001), sum over overlapping windows and divide with a denominator floor of 0.001. Quantization to uint8 happens once at the end.

Each model call consumes only a single cube and the direction derived from the axis. There is no path from flattened maps, annotations, prior predictions, manuscript identity or text models into the detector. The scoring programs look up positions in completed outputs. The same weights, angles and settings apply to all scans. GPU kernels can cause small numerical differences between machines.

## Offline checks

```bash
python runner/test_assets.py
python runner/test_catalogue.py
python runner/test_sparse.py
python runner/test_volume.py
python runner/test_cli.py
```

These cover checkpoint verification, all thirteen scan definitions, missing data, overlap, bounds, incomplete writes, resuming and a synthetic identity model. To check just the public array headers online, add `--online` to the catalogue test. See [the evaluation](EVALUATION.md) for real CT comparisons.

## Attribution

Original code is under [MIT](LICENSE). The [field checkpoint](weights/field.npz) is under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Upstream weights, data, axes and derived code retain their own terms. See [provenance](PROVENANCE.md) for credits, training regions and sources. Developed with OpenAI Codex. This repository contains no unpublished scroll images or proposed readings.
