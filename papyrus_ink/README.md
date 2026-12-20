# Python package

Run from the [repository root](../README.md). The CLI is `python -m papyrus_ink`. The [inference guide](../docs/INFERENCE.md) covers dependencies, weights, input format and restart options.

For integration in an existing program, build `InkModel` once per process and call it with a single native `uint8` array of shape `(192, 192, 192)` at a time. Check the physical pitch before using the fixed geometry.

```python
from papyrus_ink import stream
from papyrus_ink.crop import InkModel

raw = stream.open_source("scan.zarr")
stream.check_spacing(9.366)
model = InkModel("weights", device="cuda")
tile = stream.read_tile(raw, (114, 31, 27))
score = model(tile)
core = score[32:-32, 32:-32, 32:-32]
```

The core is 128³ in Z, Y, X order. The surrounding halo is zero. The example index assumes the PHerc. 0841 level-zero coordinate grid.

[Geometry](geometry.py), [tracing](trace.py), [reading](crop.py) and [fusion](fusion.py) use only the current cube. [Evaluation](evaluation.py), [reference sampling](reference841.py) and [visualization](review.py) are separate from prediction.
