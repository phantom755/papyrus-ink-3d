# From a raw cube to an ink volume

The task is to assign scores to **voxels**. Papyrus is usually several voxels thick and layers can touch. A high score on a nearby layer can be as misleading as a missed stroke. The algorithm therefore keeps track of which observed surface supports each prediction.

## One crop

The production tiler supplies a `192 × 192 × 192` array of native unsigned 8-bit CT intensities, in Z, Y, X order. A side measures 1.80 mm at 9.362 µm. The callable returns a float32 array of the same dimensions. Its central 128³ cells are scored and the context border is zero. A constant cube returns zero. The model uses no precomputed surfaces, poses, labels, physical location, scan-wide statistics or neighboring predictions. The same code and model constants apply to every scroll.

### Two ways to find a writing surface

The first pathway grows connected regions. The second traces ridges. Each produces its own geometry from exactly the same CT array and does its own reading before fusion.

#### First pathway

1. **Find likely recto voxels.** Clip intensity to [0, 212] and apply M7's fixed training normalization. Use the foreground logit difference and round its sigmoid to the nearest multiple of 1/255. The 3D network runs once per nonconstant crop. The optional split-convolution implementation limits temporary memory by evaluating consecutive output planes with their full input halos. Instance normalization still sees the full feature map.
2. **Keep close sheets separate.** Identify six-connected seeds at probability 0.87 or higher. Discard seeds smaller than 192 voxels. Expand each by up to five face steps inside the 0.32 support mask. A voxel can have only one owner. A tie goes to the lower numbered seed. These rules limit growth across uncertain contacts. A high-confidence connection can still merge two sheets.
3. **Fit a local height field.** Ignore components with fewer than 448 points or too little support in the retained central volume. Compute a confidence-weighted principal frame, with greater weight near the crop center. Project the component onto its tangent plane. Fit its height by smoothing the weighted height sum and the weights separately. Where residuals are large, downweight outliers and repeat once. Extend missing heights from the nearest reliable value for context. Extended regions receive no new output support.
4. **Revisit a possible merge.** If a fit would drop at least 640 voxels and at least 14% of that patch, search for two or more separate cores at probability 0.94. An otherwise eligible component with at least 1,024 points that fails height fitting altogether is also reconsidered, with zero original support. In this pass a seed needs 96 voxels and can grow by up to ten steps, restricted to its original owner. Replace that patch only if at least two separate fits survive and their total supported voxel count exceeds 1.04 times the old count plus 96. This improves coverage in some folds. It cannot fix an absent surface.
#### Second pathway

1. **Estimate an alternative recto band.** Standardize intensity using the cube mean and standard deviation, with a minimum divisor of one. Apply the [restricted ATLAS-mini-H model](SURFACE.md) to this single cube. Its DINOvol encoder uses all keys for each group of attention queries. The split changes workspace size without cropping the key set. Quantize the sigmoid of the band logit to eight bits. The decoder's normal prediction is checked for finiteness and discarded.
2. **Trace local ridges.** A gradient structure tensor gives a dominant normal. Cast grid-aligned rays along its largest component. The [tracer](../papyrus_ink/trackband.rs) looks for separated local maxima after a three-tap smoothing step. It estimates subvoxel depth around each peak and scores possible links to adjacent rays by tilt-corrected depth change, ambiguity and strength. Process links from cheapest up through cost 29. A union is forbidden if two components already visit a common ray. This prevents a path around a contact from folding a second sheet back onto its first. Strong curvature can split a real sheet.
3. **Restore supported voxels.** Keep components of at least 152 peaks. Assign above-floor voxels within three steps of a peak, clipped at the midpoint to the next peak. Use the same local height fit as in the first pathway. Each voxel has at most one owner in each pathway. The two pathways can disagree.

#### Read each fitted surface

1. **Choose the direction.** Compare CT samples at distances 2, 4 and 6 on either side of the local sheet normal. Estimate the denser side, then combine the evidence with votes from other patches inside this same cube. The voting weight depends on relative normal direction, covered area and agreement with the fitted height field. There is no scroll-specific orientation table.
2. **Read the two views.** Trilinearly sample stacks from the original CT. Outside the crop the grid sampler replicates its border value. Reader V3 receives offsets +8 through −8 and V4 receives +6 through −10. Clip each stack to its 1st and 99th percentiles and normalize by its median and scaled median absolute deviation. These statistics use every thirteenth flattened element of that stack. Readers run in evaluation mode. Average their logits.
3. **Return to native coordinates.** Bilinearly sample the logit field at each owned voxel's projected position. Apply the sigmoid and assign the result only when the absolute height residual is below three voxels. Leave all other voxels at zero. Scores express relative evidence. A zero includes lack of surface support, and a large value does not certify a letter.

### Combine evidence inside the retained core

Round the two responses to byte scores `A` and `B`. Let `d` be the absolute fitted height residual of the second pathway in voxels, rounded to 1/64 voxel. Define `t = clip((3 − d) / 2, 0, 1)`. The [fusion code](../papyrus_ink/fusion.py) has three cases.

- If only A is present or neither is present, keep A.
- Where both are present use `A + 0.5 × t × (B − A)`. This gives equal weight close to the second fitted surface and returns toward A farther from it.
- Where only B is present use `round(B × (0.5 + 0.5 × t))`. Multiply that value by 0.66 when some nonzero A falls in the centered 5³ neighborhood, restricted to this core. This demotes a second band next to an existing peak. It does not erase a genuinely separate signal.

Round the result to the nearest integer with ties to even. The continuous outputs of the callable are these bytes divided by 255. This rule introduces no supported voxels beyond the union of the two input supports. No new parameters are learned.

## Tiling

The CLI places the first retained block at the native origin. For block index `i` on each axis, its input spans `[128i − 32, 128i + 160)`. Positions outside the scan are zero padded. Discard the 32-voxel border and write the remaining 128 voxels per axis, intersected with the requested output bounds. There is no voting across cubes. An interval cut out of a run on the full scan has the same context as that interval requested on its own. A Z-range may need to read a small input halo outside the requested interval.

Each output chunk stores the relative score multiplied by 255 and rounded to the nearest integer. QC and visualization code should check the bounds and completion status before interpreting zeros. The completion array has a separate marker for each output block. Write the data before the marker. Parallel workers split the Z blocks into disjoint partitions. A final pass checks all requested markers before marking the whole job complete.

## Known failure modes

- A missing M7 surface, a tight fold, a small flake, a tangent view or a fused component can leave part of a stroke unscored.
- The denser side is an estimate. A reversal changes which layers the reader receives. Background fibers and compression ridges can resemble strokes.
- The two readers share training sources. Agreement is useful for ranking and cannot independently prove that a character is real.
- Every output voxel belongs to one input cube. Scores can change across block boundaries. Two nearby layers can both enter a reader's stack even when the output is assigned to a single layer.
- The pipeline works on native scans in the target sampling range. It does not claim the same sensitivity at other resolutions. Neither the components nor this ensemble establish chemical ink ground truth.

## How to audit isolation

[The model entry point](../papyrus_ink/crop.py) accepts only a CT cube once weights are loaded. Layer grouping and extraction are in [geometry.py](../papyrus_ink/geometry.py). [stream.py](../papyrus_ink/stream.py) supplies the cube and writes the core. [benchmark.py](../benchmark.py) uses annotation geometry solely to request and score blocks after a model has been fixed. The model does not import the benchmark.
