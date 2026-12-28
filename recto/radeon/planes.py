"""MIT. Reduce the workspace of selected frozen convolutions in Papyrus Ink 3D.

Only linear operations are split. Instance normalization, statistics and
activations always receive the complete tensor for the current input cube.
"""
from torch import nn
from torch.nn import functional as F
import torch


class PlaneConv(nn.Module):
    """Fold each input window in Z into the channels of a 2D convolution."""

    def __init__(self, conv, planes):
        super().__init__()
        if not isinstance(conv, nn.Conv3d) or conv.groups != 1 or conv.padding_mode != "zeros":
            raise ValueError("expected a dense, zero-padded Conv3d")
        k, s = conv.kernel_size[0], conv.stride[0]
        if (k not in (1, 3) or conv.kernel_size != (k,) * 3 or
                s not in (1, 2) or conv.stride != (s,) * 3 or
                conv.dilation != (1, 1, 1) or conv.padding != (k // 2,) * 3):
            raise ValueError("unsupported kernel, padding, stride or dilation")
        if type(planes) is not int or planes < 1:
            raise ValueError("expected a positive integer plane count")
        self.k, self.s, self.planes = k, s, planes
        # O,I,Z,Y,X -> O,(Z,I),Y,X. Keep each new channel dimension contiguous.
        weight = conv.weight.detach().permute(0, 2, 1, 3, 4)
        weight = weight.reshape(conv.out_channels, k * conv.in_channels, k, k)
        self.register_buffer("kernel", weight.contiguous(memory_format=torch.channels_last))
        self.register_buffer("bias", None if conv.bias is None else conv.bias.detach())

    def forward(self, x):
        n, c, d, h, w = x.shape
        out_c = self.kernel.shape[0]
        s, k, pad = self.s, self.k, self.k // 2
        od, oh, ow = ((v + s - 1) // s for v in (d, h, w))
        inp = x.permute(0, 2, 3, 4, 1)
        if k == 1:
            out = F.linear(inp[:, ::s, ::s, ::s], self.kernel[:, :, 0, 0], self.bias)
            return out.permute(0, 4, 1, 2, 3)

        target = None
        for a in range(0, od, self.planes):
            b = min(a + self.planes, od)
            # Adjacent slabs read overlapping input planes. Only the two true
            # volume boundaries may require padding along the depth axis.
            lo, hi = a * s - pad, (b - 1) * s + pad + 1
            part = inp[:, max(0, lo):min(d, hi)]
            if lo < 0 or hi > d:
                part = F.pad(part, (0, 0, 0, 0, 0, 0, max(0, -lo), max(0, hi - d)))
            part = part.unfold(1, k, s).transpose(-1, -2)
            part = part.reshape(n * (b - a), h, w, c * k).permute(0, 3, 1, 2)
            out = F.conv2d(part, self.kernel, self.bias, stride=s, padding=pad)
            del part
            out = out.permute(0, 2, 3, 1).reshape(n, b - a, oh, ow, out_c)
            if a == 0 and b == od:
                return out.permute(0, 4, 1, 2, 3)
            if target is None:
                target = out.new_empty(n, od, oh, ow, out_c)
            target[:, a:b].copy_(out)
            del out
        return target.permute(0, 4, 1, 2, 3)


class Expand2(nn.Module):
    """A 2 × 2 × 2, stride-two transpose convolution writes disjoint blocks."""

    def __init__(self, conv):
        super().__init__()
        if (not isinstance(conv, nn.ConvTranspose3d) or conv.groups != 1 or
                conv.kernel_size != (2, 2, 2) or conv.stride != (2, 2, 2) or
                conv.padding != (0, 0, 0) or conv.output_padding != (0, 0, 0) or
                conv.dilation != (1, 1, 1)):
            raise ValueError("expected non-overlapping, factor-two upsampling")
        self.channels = conv.out_channels
        # I,O,Z,Y,X -> (Z,Y,X,O),I so the last four output axes can be interleaved.
        weight = conv.weight.detach().permute(0, 2, 3, 4, 1)
        self.register_buffer("kernel", weight.reshape(conv.in_channels, -1).T.contiguous())
        self.register_buffer("bias", None if conv.bias is None else conv.bias.detach().repeat(8))

    def forward(self, x):
        n, _, d, h, w = x.shape
        out = F.linear(x.permute(0, 2, 3, 4, 1), self.kernel, self.bias)
        out = out.view(n, d, h, w, 2, 2, 2, self.channels)
        out = out.permute(0, 1, 4, 2, 5, 3, 6, 7)
        return out.reshape(n, 2 * d, 2 * h, 2 * w, self.channels).permute(0, 4, 1, 2, 3)


def convert(model, planes):
    """Validate first, then substitute every use of each frozen convolution."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("conversion is for frozen inference models only")
    layers = (nn.Conv3d, nn.ConvTranspose3d)
    if isinstance(model, layers):
        raise ValueError("pass a model containing the layers to convert")
    replacements, edits = {}, []
    for parent in model.modules():
        # The same child may be registered multiple times in the decoder.
        # named_children() would silently suppress the second registration.
        for name, child in parent._modules.items():
            if not isinstance(child, layers):
                continue
            if child not in replacements:
                layer = Expand2(child) if isinstance(child, nn.ConvTranspose3d) else PlaneConv(child, planes)
                replacements[child] = layer.eval()
            edits.append((parent, name, replacements[child]))
    for parent, name, layer in edits:
        setattr(parent, name, layer)
    if any(isinstance(m, layers) for m in model.modules()):
        raise RuntimeError("incomplete conversion")
    return len(replacements)


def prepare(detector):
    """Use the original detector formula, four camera layers at a time."""
    counts = (convert(detector.surface, 16), convert(detector.ink, 17), convert(detector.other, 17))
    if counts != (72, 3, 3):
        raise ValueError(f"unexpected v2 layer counts {counts}")
    detector.batch = 4
    return detector
