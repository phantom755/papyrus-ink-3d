"""MIT. Predict writing-surface proximity from the CT rays of one local chart.
The burst has 25 linearly interpolated samples, from inward to outward.
The output gives 9 independent proximity logits for offsets -4 through +4.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
RAYS=12
RAD=4

def normalize(x,good):
    # One statistic per chart, inside the current crop. No outside samples.
    dims=(1,2,3)
    good=good.to(x.dtype)
    n=good.sum(dims,keepdim=True).clamp_min(1.)
    x=good*x
    mid=x.sum(dims,keepdim=True)/n
    z=(x-mid)*good
    sd=(z.square().sum(dims,keepdim=True)/n).clamp_min(25.).sqrt()
    z=(z/sd).clamp(-4,4)
    # Detrend without removing slow low-contrast surface gradients entirely.
    coarse=F.avg_pool2d(z.mean(1,keepdim=True),9,1,4,count_include_pad=False)
    return ((z-.65*coarse)*good).contiguous(memory_format=torch.channels_last)

class Residual(nn.Module):
    def __init__(self,n,d):
        super().__init__()
        self.branch=nn.Sequential(nn.Conv2d(n,n,3,padding=d,dilation=d,bias=False),nn.BatchNorm2d(n),nn.SiLU(),
                                  nn.Conv2d(n,n,3,padding=1,bias=False),nn.BatchNorm2d(n))
        nn.init.constant_(self.branch[-1].weight,.1)
    def forward(self,x):
        return F.silu(x+self.branch(x))
class Depth(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.input=nn.Sequential(nn.Conv2d(2*RAYS+1,width,1,bias=False),nn.BatchNorm2d(width),nn.SiLU())
        self.body=nn.Sequential(*[Residual(width,d)for d in (1,2,3,1)])
        self.head=nn.Conv2d(width,2*RAD+1,1)
    def forward(self,x):
        return self.head(self.body(self.input(x)))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save_weights(p,net):
    np.savez(p,**{k:v.detach().cpu().numpy()for k,v in net.state_dict().items()})
    return sha(p)
def load_weights(p,digest,width=32,device='cpu'):
    if sha(p)!=digest:raise ValueError('weight checksum')
    net=Depth(width)
    with np.load(p,allow_pickle=False)as arrays:
        expected=net.state_dict()
        if set(expected)!=set(arrays.files)or len(arrays.files)!=len(expected):raise ValueError('weight fields')
        state={}
        for name,ref in expected.items():
            v=arrays[name]
            if v.shape!=tuple(ref.shape) or v.dtype!=ref.numpy().dtype or not np.isfinite(v).all():raise ValueError(name)
            state[name]=torch.from_numpy(v)
    net.load_state_dict(state,strict=True)
    return net.to(device,memory_format=torch.channels_last).eval().requires_grad_(False)
