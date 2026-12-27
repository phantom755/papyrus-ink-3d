"""Published Reader and surface architectures, adapted from Papyrus Ink 3D. MIT."""
import numpy as np
import torch
from torch import nn
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet

def resunet(d, ci, co):
    return ResidualEncoderUNet(
        input_channels=ci,
        n_stages=6,
        features_per_stage=[32, 64, 128, 256, 320, 320],
        conv_op=nn.Conv3d if d == 3 else nn.Conv2d,
        kernel_sizes=[[3] * d] * 6,
        strides=[[1] * d] + [[2] * d] * 5,
        n_blocks_per_stage=[1, 3, 4, 6, 6, 6],
        num_classes=co,
        n_conv_per_stage_decoder=[1] * 5,
        conv_bias=True,
        norm_op=nn.InstanceNorm3d if d == 3 else nn.InstanceNorm2d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )

class Reader(nn.Module):
    def __init__(self, path):
        super().__init__()
        ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        self.config = ck["config"]
        self.base = resunet(2, 32, 1)
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.LeakyReLU(0.01, True),
            nn.Conv3d(16, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.LeakyReLU(0.01, True),
        )
        self.attend = nn.Conv3d(16, 1, 1)
        state = {}
        for k, v in ck["model"].items():
            key = (
                k.replace("network.shared_encoder.", "base.encoder.")
                .replace("network.shared_decoder.", "base.decoder.")
                .replace("network.task_heads.ink.", "base.decoder.seg_layers.4.")
                .replace("depth_fusion.features.", "stem.")
                .replace("depth_fusion.attention_logits.", "attend.")
            )
            state[key] = v
            if key.startswith("base.encoder."):
                state[key.replace("base.encoder.", "base.decoder.encoder.")] = v
        missing, extra = self.load_state_dict(state, strict=False)
        assert (
            all(
                x.startswith("base.decoder.seg_layers.") and ".4." not in x
                for x in missing
            )
            and not extra
        ), (missing[:6], extra[:6])
        assert len(missing) == 8

    def forward(self, x):
        f = self.stem(x[:, None].to(next(self.parameters()).dtype))
        a = self.attend(f).float().softmax(2).to(f.dtype)
        z = torch.cat([(a * f).sum(2), f.amax(2)], 1)
        return self.base(z)[:, 0].float()

class M7(nn.Module):
    def __init__(self, path):
        super().__init__()
        with torch.serialization.safe_globals(
            [
                np.dtype,
                np._core.multiarray.scalar,
                np.dtypes.Float64DType,
                np.dtypes.Float32DType,
                np.dtypes.Int64DType,
                np.dtypes.Int32DType,
            ]
        ):
            ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        self.base = resunet(3, 1, 2)
        self.base.load_state_dict(ck["network_weights"], strict=True)

    def forward(self, ct):
        x = ((ct.float().clamp(0, 212.0) - 87.54424286) / 47.74376678).to(
            next(self.parameters()).dtype
        )
        out = self.base(x[:, None])
        return torch.sigmoid(out[:, 1].float() - out[:, 0].float())
