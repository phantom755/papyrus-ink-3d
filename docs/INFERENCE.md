# Run a prediction

Use a clean checkout in a writable directory. Run the commands from the project root. Review the [data terms](https://dl.ash2txt.org/LICENSE.txt) and [component notices](PROVENANCE.md) before downloading data or weights.

## Environment

Development used 64-bit Python 3.12.10 on Windows, PyTorch 2.9.1, torchvision 0.24.1, and Rust 1.98.1 with the system linker. The native tracer uses the Rust 2021 edition and has no external crates. Build it on the target machine.

Make and activate a Python virtual environment. Install a matched pair of PyTorch and torchvision wheels for the accelerator. The tested GPU was an AMD Radeon RX 7900 XTX with 24 GB, using ROCm 7.2.1 builds. PyTorch uses the device name `cuda` on ROCm too. For a CPU-only installation, run `python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu` and add `--device cpu` to the inference commands.

Install the pinned dependencies and compile the tracer.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m papyrus_ink.trace
python -m unittest discover -s tests -v
```

Download, validate and assemble the fixed model. Allow space for 3.78 GB of checkpoint bytes plus the pinned upstream modules, coordinate inventory and temporary files.

```sh
python assemble.py --download --weights weights --report assembly.json
```

This step downloads and executes source code from repositories listed in [auxiliary.json](../papyrus_ink/auxiliary.json) after checking hashes. Review those dependencies and their licenses. To verify the same files offline omit `--download`. The report records the model sources, the surface window audit and the empty list of new training regions. Use one model instance per inference process. Run model assembly and inference as separate commands.

The default weight directory is `weights` under the current directory. Change it with `--weights PATH` or the `INK_WEIGHTS` environment variable. Keep this directory intact. The model loads the exact tensor files and pinned upstream source on a fresh process without fetching new files.

## Try one real cube

After model assembly, [example.py](../example.py) exercises the full CLI without downloading an entire scroll. Use a new folder. Review the data terms before running the public download command.

```sh
python example.py --work work/example --public-ct
python example.py --work work/example --verify-only
```

The program downloads 27 native CT chunks of PHerc. 0841 (about 57 MB). To use your own complete scan instead, replace `--public-ct` with `--source scan.zarr`. The script checks the input digest, places that exact 192³ cube inside a temporary field of view and requests only its central core. The translation by multiples of 128 preserves the full-volume tiling. Outside the input cube the example contains no useful data.

On the development GPU the 2,097,152 output bytes included 993,248 positive values. The maximum was 224. Use `--verify-only --exact` to require the recorded byte digest. The ordinary check permits differences between platforms. This test verifies the installation on one selected nonconstant crop. It does not assess accuracy.

## Input and output

The input can be a local Zarr v2 group with a level-zero array called `0`, the level-zero Zarr v2 array itself, or a `.npy` array. Use unsigned eight-bit intensities in native Z, Y, X order. Keep the native origin. Input voxels must be isotropic. `--voxel-um` records the scan's actual pitch and enforces the 2.5 mm limit. It does not rescale data or tune a model. The intended operating range is approximately 8 to 9.4 µm.

Use a **complete** copy of the input. Zarr treats absent chunks as the declared fill value and cannot distinguish a missing download from a legitimate implicit fill chunk. The input directory stays read-only. Supply a new output path outside it.

The first command evaluates a single native 128³ output block with surrounding context on PHerc. 0841, scan `20250821151531`. Its center in Z, Y, X is (14656, 4032, 3520). The second requests a thin interval across the entire volume width and height. Omitting all three bounds runs the entire volume.

```sh
python -m papyrus_ink scan.zarr patch.zarr --voxel-um 9.366 --z 14592 14720 --y 3968 4096 --x 3456 3584
python -m papyrus_ink scan.zarr strip.zarr --voxel-um 9.366 --z 14592 14720
python -m papyrus_ink scan.zarr whole.zarr --voxel-um 9.366
```

All requested bounds are half-open, with stop excluded. Partial runs still use the **full native shape** and the same origin. Do not shift coordinates by the requested low corner when reading the output. A single strip across this example involves up to 61 × 61 input cubes. Test one block before committing to a large job.

The output is a Zarr v2 group with OME-NGFF 0.4 multiscale metadata for one level. The array `0` has 128³ chunks, Zstandard compression and implicit fill value zero. Divide its unsigned bytes by 255 to obtain relative scores. They are not calibrated probabilities. Zero can mean no supported point, zero evidence, a constant block or unrequested space. Check both the bounds and the completion status.

```python
import zarr

g = zarr.open_group("patch.zarr", mode="r")
assert g.attrs["complete"]
print(g.attrs["job"]["bounds"])
p = g["0"][14592:14720, 3968:4096, 3456:3584]
print(p.shape, p.max() / 255)
```

For evaluation, start with the maximum over normal offsets −4 through +4 native voxels around the recto. Also inspect the peak position, neighboring sheets and the narrower −2 through +2 interval. This projection is applied **after inference**. No mesh enters the model. Each original output voxel is a prediction from one input cube.

## Resume or parallelize

For a single worker, repeat the original command with `--resume` after interruption. Completed cores are skipped. The job header checks the resolved input path, input shape, bounds, pitch, partition count, version, device and chart batch size. It cannot detect edited bytes at the same path, changed source code or damaged completed chunks. Use a fresh destination after such changes.

Multiple workers can write disjoint Z blocks to a shared directory. Use the same resolved paths, code, settings and input for all workers. First initialize once. Then start exactly one worker per zero-based shard number on separate devices or machines. Wait for both workers to finish before finalizing.

```sh
python -m papyrus_ink scan.zarr job.zarr --voxel-um 9.366 --z 14592 14848 --shards 2 --initialize
python -m papyrus_ink scan.zarr job.zarr --voxel-um 9.366 --z 14592 14848 --shards 2 --shard 0
python -m papyrus_ink scan.zarr job.zarr --voxel-um 9.366 --z 14592 14848 --shards 2 --shard 1
python -m papyrus_ink scan.zarr job.zarr --voxel-um 9.366 --z 14592 14848 --shards 2 --finalize
```

The worker number partitions native Z block indices round-robin starting at the first requested block. Limit the count to the number of requested Z blocks. Select a device using the accelerator runtime's per-process visibility controls. A shard resumes automatically. A worker writes the payload before setting its marker in `done`. Only finalization checks the complete marker grid and sets the group completion attribute. Do not start concurrent writers for a single shard.

## Cost and numerical details

Each active input requires two surface networks, a variable number of local fits and two readers per fitted chart. The default batch size of four refers to charts within one cube. It never combines CT inputs. The 256 MiB cache holds source Zarr chunks. Adjust with `--cache-mb`. Host RAM use also includes the model, tensor workspaces and intermediate surfaces. Whole volumes can require hundreds of thousands of cubes, substantial storage and many GPU days. Constant inputs are skipped. The released measurements use selected native cubes.

For an interval [a,b), the number of blocks along that axis is `ceil(b / 128) − floor(a / 128)`. Multiply the three block counts for an upper bound on model calls. Each written block occupies up to 2 MiB of uncompressed score data. For throughput planning, time several representative blocks after warm-up on your hardware. Varying numbers of sheets and different I/O paths make short timing runs unreliable.

GPU execution uses float16 autocast for the neural passes and full precision for projection and score normalization. CPU execution disables autocast. Numeric rounding and ties near geometry thresholds can change local decisions between devices. A warning about unfused RMS normalization with mixed weight and input types may appear on ROCm. Both surface predictions and ink logits are checked for nonfinite values. For the benchmark and reported operating point retain `--batch 4` and vary no settings between scans.
