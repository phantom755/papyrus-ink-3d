"""MIT. Multi-scale depth-only model for a coherent writing-side location."""
from depth_net import Depth,Residual,RAD,sha
import torch,numpy as np
from torch import nn
from torch.nn import functional as F

def local_ct(x,good):
    # Local statistics make a 64 px training cut and a 256 px deployment view comparable.
    g=good.float()
    avg=lambda v:F.avg_pool2d(v.mean(1,keepdim=True),23,1,11,count_include_pad=False)
    cnt=avg(g).clamp_min(.01)
    mean=avg(x*g)/cnt
    var=(avg(x.square()*g)/cnt-mean.square()).clamp_min(100.)
    pixel=(x*g).sum(1,keepdim=True)/g.sum(1,keepdim=True).clamp_min(1.)
    z=(x-(.68*mean+.32*pixel))*torch.rsqrt(var)
    return (g*z.clamp(-4,4)).contiguous(memory_format=torch.channels_last)

def block(inc,out,k,stride=1):
    return nn.Sequential(nn.Conv2d(inc,out,k,stride,k//2,bias=False),nn.BatchNorm2d(out),nn.SiLU())
class Context(nn.Module):
    def __init__(self,width=40):
        super().__init__()
        d=int(width);w=2*d
        self.start=nn.Sequential(block(25,d,1),Residual(d,1),Residual(d,1))
        self.halfres=nn.Sequential(block(d,w,3,2),Residual(w,1),Residual(w,1))
        self.quarterres=nn.Sequential(block(w,w,3,2),Residual(w,1),Residual(w,2),Residual(w,1))
        self.decode=nn.Sequential(block(w*2,w,1),Residual(w,1),block(w,d,1))
        self.fine=nn.Sequential(block(2*d,d,1),Residual(d,1),Residual(d,1))
        self.pred=nn.Conv2d(d,2*RAD+1,1)
    def forward(self,x):
        a=self.start(x)
        b=self.halfres(a)
        c=self.quarterres(b)
        def cat(s,z):
            return torch.cat([s,F.interpolate(z,size=s.shape[2:],mode='bilinear',align_corners=False)],1)
        return self.pred(self.fine(cat(a,self.decode(cat(b,c)))))

def build(config):
    width=config['width']
    if config['network']=='compact':return Depth(width)
    if config['network']=='context':return Context(width)
    raise ValueError('unrecognised depth network')
def restore(f,digest,config,device):
    if sha(f)!=digest:raise ValueError('depth checksum')
    net=build(config)
    tensors={}
    with np.load(f,allow_pickle=False)as z:
        expected=net.state_dict()
        if set(z.files)!=set(expected)or len(z.files)!=len(expected):raise ValueError('weight keys')
        for key,ref in expected.items():
            x=z[key]
            if x.shape!=tuple(ref.shape)or x.dtype!=ref.numpy().dtype or not np.isfinite(x).all():raise ValueError(key)
            tensors[key]=torch.from_numpy(x)
    net.load_state_dict(tensors,strict=True)
    return net.to(device,memory_format=torch.channels_last).eval().requires_grad_(False)
