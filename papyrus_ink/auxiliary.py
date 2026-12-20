"""Load the restricted-training ATLAS-mini-H surface model, fully pinned.

No original all-data ATLAS-mini-H weights or hub initializers are used. This
loader expects the public restricted decoder and the DINOvol teacher. Upstream
implementations and their notices are downloaded only by explicit request.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from . import weights
from .bounded import optimize

MANIFEST = Path(__file__).with_name("auxiliary.json")
ALLOWED = "AlexSychovUN/atlas-mini-h-allowed"
BACKBONE = "scrollprize/g256_compassrope_qknorm_step_781000"


def records():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if [x["repository"] for x in data["checkpoints"]] != [ALLOWED, BACKBONE]:
        raise ValueError("Only the declared restricted model and backbone may be used")
    return data


def sources(root, download=False):
    items = records()["files"]
    result = {}
    for item in items:
        relative = Path(item["name"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.parts[0] not in ("atlas", "dinovol")
        ):
            raise ValueError("Invalid source path")
        content = weights.obtain(
            Path(root) / "mini" / relative, item["url"], item, download
        ).read_bytes()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError("Source does not match the pinned release")
        result[item["name"]] = content
    return result


def verified(root, download=False):
    code = sources(root, download)
    files = [weights.fetch(root, item, download) for item in records()["checkpoints"]]
    return code, files


@lru_cache(maxsize=1)
def _classes(frozen_sources):
    # Import from a fresh temporary tree. No existing bytecode or unlisted
    # modules from the model cache are visible to the interpreter.
    if any(key == "dinovol_2" or key.startswith("dinovol_2.") for key in sys.modules):
        raise RuntimeError(
            "Run the predictor in a fresh process without another DINOvol import"
        )
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in frozen_sources:
            dst = Path(tmp) / name
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.write_bytes(data)
        folder = str(Path(tmp) / "dinovol")
        sys.path.insert(0, folder)
        try:
            spec = importlib.util.spec_from_file_location(
                "papyrus_ink_verified_atlas", Path(tmp) / "atlas" / "model.py"
            )
            atlas = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(atlas)
            from dinovol_2.model.dinov2_eva import EvaAttention
        finally:
            sys.path.remove(folder)
    return atlas, EvaAttention


def by_query(self, q, k, v, *, attn_mask=None, spatial_shape=None):
    """Split attention at inference along queries, keeping every key per query."""
    if self.training or attn_mask is not None:
        raise ValueError("Expected unmasked inference attention")
    key = k.transpose(-2, -1).contiguous()
    v = v.contiguous()
    step = 512 if k.size(2) <= 7000 else 256
    factor = math.sqrt(1.0 / q.size(-1))
    parts = []
    for start in range(0, q.size(2), step):
        x = q[:, :, start : start + step].contiguous()
        dot = torch.matmul(x, key)
        attention = (dot.float() * factor).softmax(-1).to(v.dtype)
        parts.append(torch.matmul(attention, v))
    return torch.cat(parts, 2)


def construct(code, files):
    atlas, attention = _classes(tuple(sorted(code.items())))
    fine_path, base_path = files
    if atlas.BASE_REPO != BACKBONE or atlas.BASE_FILE != base_path.name:
        raise ValueError("Backbone release mismatch")
    with torch.serialization.safe_globals(
        [
            np.dtype,
            np.ndarray,
            np._core.multiarray._reconstruct,
            np.dtypes.UInt32DType,
            np.dtypes.Float64DType,
            np.dtypes.Int64DType,
            np.dtypes.Float32DType,
            np.dtypes.UInt8DType,
        ]
    ):
        ck = torch.load(base_path, weights_only=True, mmap=True, map_location="cpu")
    state, role = atlas.backbone_state(ck)
    if role != "teacher":
        raise ValueError("Unexpected backbone role")
    backbone = atlas.build_backbone(dict(atlas.BACKBONE, grad_checkpointing=False))
    backbone.load_state_dict(state, strict=True)
    backbone.return_embed_skips = True
    backbone.embed_skip_grid_start = 0
    # Bypass the public constructor's automatic checkpoint retrieval.
    model = atlas.AtlasMiniH.__new__(atlas.AtlasMiniH)
    torch.nn.Module.__init__(model)
    model.backbone = backbone
    model.decoder = atlas.Decoder()
    model.set_trainable_blocks(0)
    fine = load_file(fine_path)
    prefixes = tuple(f"backbone.blocks.{i}." for i in range(6, 10)) + (
        "backbone.norm.",
        "decoder.",
    )
    required = {
        name for name, _ in model.named_parameters() if name.startswith(prefixes)
    }
    if set(fine) != required:
        raise ValueError("The restricted checkpoint has missing or extra tensors")
    _, extra = model.load_state_dict(fine, strict=False)
    if extra:
        raise ValueError("Unrecognized restricted model tensors")
    count = 0
    for part in model.modules():
        if type(part) is attention:
            part._attention = types.MethodType(by_query, part)
            count += 1
    if count != 10:
        raise ValueError("Unexpected attention layout")
    return optimize(model, limit=18000000).eval()


def load(root):
    return construct(*verified(root))


def surface(model, raw):
    logits, normal = model(raw[None])
    if not torch.isfinite(logits).all() or not torch.isfinite(normal).all():
        raise FloatingPointError("Nonfinite restricted model output")
    p = logits[0, 0].float().sigmoid().mul(255).round().byte().cpu().numpy()
    if p.shape != tuple(raw.shape):
        raise ValueError("Surface response changed the voxel grid")
    return p.astype(np.float32) / 255
