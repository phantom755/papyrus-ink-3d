"""Inference in one raw CT cube, isolated from the volume I/O layer."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from . import fusion, trace, weights
from .bounded import optimize
from .geometry import charts, samples
from .networks import M7, Reader


def standardize(x: torch.Tensor) -> torch.Tensor:
    """Clip per stack and scale by its median absolute deviation.

    The fixed sampling stride limits the cost of the quantiles. No statistic
    mixes charts across batch elements.
    """
    subset = x.float().flatten(1)[:, ::13]
    levels = x.new_tensor([0.01, 0.5, 0.99], dtype=torch.float32)
    lo, med, hi = torch.quantile(subset, levels, dim=1).unbind(0)
    mad = (subset - med[:, None]).abs().median(1).values
    scale = (1.4826 * mad).clamp(min=1.0)
    lo, med, hi, scale = [a.reshape(-1, 1, 1, 1) for a in (lo, med, hi, scale)]
    return (x.clip(lo, hi) - med) / scale


def reslice(raw, group, first=-10, last=8):
    """Return a B×D×H×W stack sampled on oriented, crop-local charts."""
    size = group[0].size
    pos = torch.as_tensor(np.stack([f.surface for f in group]), device=raw.device)
    normal = torch.as_tensor(np.stack([f.normal for f in group]), device=raw.device)
    steps = torch.arange(first, last + 1, dtype=torch.float32, device=raw.device)
    point = pos[:, None] + steps[None, :, None, None, None] * normal[:, None]
    # PyTorch expects x, y, z relative to the outermost voxel centers.
    grid = point.flip(-1) * (2.0 / (raw.shape[0] - 1)) - 1.0
    val = F.grid_sample(
        raw.float()[None, None],
        grid.reshape(1, -1, size, size, 3),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return val.reshape(len(group), -1, size, size)


def paint(out, field, score, distance=None):
    """Lift only to the supported part of this connected sheet."""
    valid = np.abs(field.resid) < 3.0
    if not valid.any():
        return
    v = samples(score, field.uv[valid])
    # Each voxel has at most one seed owner. Unassigned voxels stay at zero.
    index = tuple(field.pts[valid].T)
    out[index] = expit(v)
    if distance is not None:
        distance[index] = np.rint(abs(field.resid[valid]) * 64).astype(np.uint8)


class InkModel:
    """Use only verified published checkpoints, always in evaluation mode."""

    def __init__(
        self, weights_dir=weights.DEFAULT, device="cuda", batch=4, bounded=True
    ):
        if batch < 1:
            raise ValueError("Chart batch size must be positive")
        from . import auxiliary

        trace.kernel()
        self.device = torch.device(device)
        self.batch = batch
        paths = weights.verified(weights_dir)
        self.secondary = auxiliary.load(weights_dir).to(self.device).eval()
        self.surface = M7(paths["surface_m7_nnunet"]).to(self.device).eval()
        if bounded:
            optimize(self.surface)
        self.v3, self.v4 = [
            Reader(paths[f"reader-v{v}"]).to(self.device).eval() for v in (3, 4)
        ]

    def precision(self):
        return torch.autocast(
            self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"
        )

    @torch.inference_mode()
    def __call__(self, ct: np.ndarray) -> np.ndarray:
        if ct.shape != (192, 192, 192):
            raise ValueError("Expected a single 192³ ZYX cube")
        if ct.dtype != np.uint8:
            raise TypeError("Expected the original 8-bit voxel intensities")
        out = np.zeros(ct.shape, dtype=np.float32)
        if ct.max() == ct.min():
            return out
        x, y, d = self.branches(ct)
        out[32:-32, 32:-32, 32:-32] = fusion.combine(x, y, d).astype(np.float32) / 255
        return out

    @torch.inference_mode()
    def branches(self, ct):
        from . import auxiliary

        raw = torch.as_tensor(np.ascontiguousarray(ct), device=self.device)
        with self.precision():
            p = self.surface(raw[None])[0]
        if not bool(p.isfinite().all()):
            raise FloatingPointError("Nonfinite surface response")
        # Quantize the intermediate exactly as in the validation cache.
        strength = (p * 255).round().byte().cpu().numpy().astype(np.float32) / 255
        primary = self.read(raw, charts(ct, strength, inner=128))
        del p, strength
        with self.precision():
            response = auxiliary.surface(self.secondary, raw)
        distance = np.zeros(ct.shape, np.uint8)
        secondary = self.read(raw, trace.sheets(ct, response, inner=128), distance)
        core = np.ascontiguousarray(distance[32:-32, 32:-32, 32:-32])
        return primary, secondary, core

    def read(self, raw, fields, distance=None):
        out = np.zeros(tuple(raw.shape), dtype=np.float32)
        for i in range(0, len(fields), self.batch):
            group = fields[i : i + self.batch]
            stack = reslice(raw, group)
            if len(group) < self.batch:
                pad = stack[0:1].expand(self.batch - len(group), -1, -1, -1)
                stack = torch.cat([stack, pad])
            # v3 reads +8 to -8. v4 reads +6 to -10 relative to the same sheet.
            x3 = standardize(stack[:, 2:19].flip(1))
            x4 = standardize(stack[:, :17].flip(1))
            with self.precision():
                logits = (self.v3(x3) + self.v4(x4)) * 0.5
            scores = logits[: len(group)].cpu().numpy()
            if not np.isfinite(scores).all():
                raise FloatingPointError("Nonfinite ink response")
            for field, score in zip(group, scores, strict=True):
                paint(out, field, score, distance)
        return np.rint(out[32:-32, 32:-32, 32:-32] * 255).astype(np.uint8)
