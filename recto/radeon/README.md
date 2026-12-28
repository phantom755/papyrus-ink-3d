# Run Papyrus Ink 3D v2 on a Radeon

This optional launcher runs the [v2 detector](../README.md) with ROCm PyTorch on an AMD GPU. It replaces selected 3D convolution operations with smaller operations on adjacent planes. This limits temporary workspace while keeping full-volume normalization. The [reference evaluation command](../README.md#quick-start) and the four weight files are unchanged. Use one backend for an entire evaluation.

## Set up

Start in `recto` in a new Python 3.12 environment. Check [AMD’s compatibility table](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html). Follow [AMD’s Windows instructions](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html) for the matching driver, runtime and PyTorch wheels. Skip the NVIDIA installation command in the main guide.

The example was tested on Windows 11 with a 24 GB Radeon RX 7900 XTX, Python 3.12.10 and PyTorch 2.9.1+rocm7.2.1. PyTorch uses the [device name `cuda` for HIP](https://docs.pytorch.org/docs/stable/notes/hip.html). Prediction requires a HIP build and `torch.cuda.is_available()` must return `True`. Keep the default device or use `--device cuda:0`.

```sh
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
python -m pip install numpy==2.3.5 zarr==2.18.7 numcodecs==0.15.2 requests==2.34.2 filelock==4.7.0
python -m pip install --no-deps dynamic-network-architectures==0.4.4
python runner/predictor.py --fetch
```

The packages above reproduce the Radeon test environment. The reference environment pins NumPy 2.2.6. The fetch command checks the included field and downloads about 1.23 GB of frozen checkpoints. For existing files use `python runner/predictor.py` to verify them offline. Pass `--weights PATH` to each command using model files if you store them elsewhere.

## Example

These commands cover the same four output blocks on PHerc. 211 as the reference example. The plan reads metadata only. The second command requests public CT and writes scores in the original volume coordinates. Use an unused directory for each run.

```sh
python radeon/predict.py --volume public --scroll 0211 --z 8576:8832 --y 3712:3840 --x 2560:2816 --group 2 --plan
python radeon/predict.py --volume public --scroll 0211 --z 8576:8832 --y 3712:3840 --x 2560:2816 --group 2 --output radeon211.zarr --stop-file pause.txt
```

To pause, create `pause.txt` in the working directory. After the process stops, remove the flag and repeat the second command with `--resume` appended. A completed run should verify four blocks and make no new predictions. Group size and prefetch can change on resume. The ledger checks the weights, inputs, geometry and source signatures, including both Radeon implementation files. It rejects a directory created by a different launcher. Keep local CT unchanged throughout a run.

This launcher uses the [streaming scheduler](../stream/README.md). Supply `--volume PATH` for a local Zarr v2 mirror. Set explicit bounds to avoid scheduling a whole scan. Start with group 2. Larger groups reduce repeated work but need more memory. The first inference on new hardware can take longer while the libraries choose and compile kernels.

## How the conversion works

After checking the original checkpoint hashes, the launcher freezes the networks and repacks weights in memory. A 3 × 3 × 3 convolution stacks the three input planes into the channel dimension, then runs 2D convolution on batches of output planes. The stride and zero padding remain the same at the true edges. A 1 × 1 × 1 kernel uses a linear projection. A stride-two transpose convolution with disjoint output blocks uses a projection and rearrangement. Each full output is assembled before normalization or activation.

The transformation covers 72 distinct M7 layers and three layers each in Argus and Reader V4. It leaves the depth model, sampling, blending and postprocessing intact. Each reader batch holds four camera layers. Different floating-point operation orders can change scores slightly.

## Checks

```sh
python -m unittest discover -s radeon -p "test_*.py"
python radeon/test_planes.py --gpu
python radeon/check_model.py
```

The first command runs offline on CPU without checkpoints. The second compares 240 pairs of convolution outputs on the GPU. The third uses all four verified model files on CPU and compares the three converted networks against the original networks on deterministic small inputs.

On the test Radeon the maximum absolute error across 240 float32 layer comparisons was 1.07e-6. On a 64³ CT patch, the mean absolute change in the mixed precision M7 response was 2.45e-4 compared with the original network on the same card. The full float32 CPU network check gave a maximum error of 0.000042 or less across the three networks.

The following comparisons use v2 scores on the same input voxels and with the same weights. The reference machine used an RTX 5090. Differences are absolute values on the 0–255 scale. The PHerc. 211 row covers the complete example above, using a verified local copy of the input. The other rows cover archived query points in one 128³ block per manuscript. All sites had contributions from eight overlapping crops.

| Input | Scores compared | Mean difference | 99th percentile | Maximum | Correlation |
|---|---:|---:|---:|---:|---:|
| PHerc. 211, all outputs | 8,388,608 | 0.02122 | 1 | 13 | 0.9999160 |
| PHerc. 841, sampled | 10,065 | 0.03527 | 1 | 1 | 0.9999143 |
| PHerc. 1447, sampled | 118,130 | 0.04377 | 1 | 7 | 0.9999675 |

On PHerc. 211, 8,388,437 values differed by at most one level. Among the 208,025 sites reaching at least 32 on either machine, the mean absolute difference was 0.1521. The Radeon example used 8.16 GB of peak PyTorch tensor allocation at group size two. Driver allocations and cached workspace may require additional memory.

We also interrupted the Radeon example after two blocks were committed. Resume kept both, wrote the other two and reproduced **all 8,388,608 values** of the uninterrupted Radeon run exactly. A final resume at group size one verified all four blocks with zero model calls.

To repeat the comparison on PHerc. 211, also run the [standard example](../README.md#test-an-existing-public-volume) on a CUDA GPU. Copy the two completed directories to the same machine and run this Python snippet. This example checks the declared region and compares the two unsigned 8-bit volumes without wrapping negative differences.

```python
import numpy as np
import zarr

def example(path):
    root = zarr.open_group(path, mode="r")
    assert root.attrs["complete"] and root.attrs["blocks"] == 4
    assert root.attrs["papyrus"]["zyx"] == [[8576, 8832], [3712, 3840], [2560, 2816]]
    block = root["0"][8576:8832, 3712:3840, 2560:2816]
    assert block.shape == (256, 128, 256) and block.dtype == np.uint8
    return block.astype(np.int16)

a, b = example("smoke.zarr"), example("radeon211.zarr")
diff = np.abs(a - b)
print("Mean, p99 and maximum", diff.mean(), np.quantile(diff, 0.99), diff.max())
print("Correlation", np.corrcoef(a.ravel(), b.ravel())[0, 1])
```

These are numerical and restart checks on a single Radeon model. They do not measure an improvement in text recognition or guarantee a speedup. For the underlying detector, see [evaluation](../EVALUATION.md) and [data and licenses](../PROVENANCE.md).
