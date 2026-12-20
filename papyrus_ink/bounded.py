import torch
import torch.nn.functional as F
from torch import nn


class Bounded(nn.Module):
    def __init__(self, conv, limit=44000000):
        super().__init__()
        self.conv = conv
        self.limit = limit

    def forward(self, x):
        c = self.conv
        assert (
            c.kernel_size == (3, 3, 3)
            and c.dilation == (1, 1, 1)
            and c.padding == (1, 1, 1)
        )
        sd, sh, sw = c.stride
        depth = (x.shape[2] + sd - 1) // sd
        dhw = (
            x.shape[0]
            * x.shape[1]
            * ((x.shape[3] + sh - 1) // sh)
            * ((x.shape[4] + sw - 1) // sw)
        )
        n = max(1, self.limit // dhw)
        if n >= depth:
            return c(x)
        n = max(1, depth // ((depth + n - 1) // n))
        padded = F.pad(x, (0, 0, 0, 0, 1, 1))
        parts = []
        for start in range(0, depth, n):
            end = min(depth, start + n)
            xx = padded[:, :, start * sd : (end - 1) * sd + 3].contiguous()
            parts.append(
                F.conv3d(
                    xx, c.weight, c.bias, c.stride, (0, 1, 1), c.dilation, c.groups
                )
            )
        return torch.cat(parts, dim=2)


def optimize(net, limit=44000000):
    seen = {}
    for m in list(net.modules()):
        for key, c in list(m._modules.items()):
            if isinstance(c, nn.Conv3d) and c.kernel_size == (3, 3, 3):
                if id(c) not in seen:
                    seen[id(c)] = Bounded(c, limit)
                m._modules[key] = seen[id(c)]
    return net
