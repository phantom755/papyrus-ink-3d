# Checks

From the repository root, install the [dependencies](../docs/INFERENCE.md), then run the following commands.

```sh
python -m papyrus_ink.trace
python -m unittest discover -s tests -v
```

These tests use synthetic arrays, small fixtures and the committed numeric reports. They need neither model files nor scan downloads. They check cube isolation, sheet ownership, reader direction, residual weighting, tiling, resume behavior, coordinate exclusions, grouped scores and local gallery encoding. Use [the example](../example.py) for a complete real-data prediction.

After generating an optional private gallery with [compare.py](../compare.py), this additional check exercises its controls in a minimal Node.js environment.

```sh
node tests/check_review.cjs work/0841.html
node tests/check_review.cjs work/1447.html
```

Review the real predictions against published masks with [the validation protocol](../docs/VALIDATION.md). The offline controls cannot decide whether text is legible.
