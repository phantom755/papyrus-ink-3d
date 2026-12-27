"""MIT. One 256-voxel CT cube and its outward direction in ZYX order.
The two output arrays are the ink numerator and coverage weight. They are
averaged by the volume driver with a fixed Gaussian window.
"""
import numpy as np
import torch
from torch.nn import functional as F
import depth_net
import camera as geometry
from context_net import local_ct

def column(t):
    """Chart-aligned S,H,W to one sorted collection of depths per pixel."""
    return t.permute(1,2,0).reshape(-1,t.shape[0]).contiguous()
def smooth_depth(x):
    return F.avg_pool1d(x[:,None],3,1,1,count_include_pad=False)[:,0]
def rolling_max(x,r):
    return F.max_pool1d(x[:,None],2*r+1,1,r)[:,0]
def ray_value(field,i,d):
    # Shape [HW, S * (2*rad+1)], [HW, W-depth] for index and d.
    # Scores have one-voxel spacing along each chart's *normal*, not its camera axis.
    k=(d+depth_net.RAD).clamp(0,depth_net.RAD*2)
    lo=k.floor().long().clamp_max(depth_net.RAD*2-1)
    f=k-lo.float()
    j=i*(2*depth_net.RAD+1)+lo
    return torch.lerp(field.gather(1,j),field.gather(1,j+1),f)
def stencil(field):
    return field.permute(2,3,0,1).contiguous().flatten(0,1).flatten(1,2)

def consensus(q,mask,r):
    if not r:return q
    # Two separable box filters on the coarser chart, normalised for missing data.
    # Spatial standard deviation is about four times the coarse radius times sqrt(2/3).
    y=F.avg_pool2d(torch.cat([q*mask[:,None],mask[:,None]],1),4,4)
    s=2*r+1
    for _ in range(2):
        y=F.avg_pool2d(y,(1,s),1,(0,r),count_include_pad=True)
        y=F.avg_pool2d(y,(s,1),1,(r,0),count_include_pad=True)
    y=y[:,:-1]/y[:,-1:].clamp_min(.015)
    return F.interpolate(y,size=q.shape[-2:],mode='bilinear',align_corners=False)


def enhanced_ct(x):
    """Boost fine CT detail for Argus only, preserving gaps and zero padding."""
    def tent(y):
        # Two adjacent box means give the separable [1, 2, 1] / 4 kernel.
        return F.avg_pool3d(F.avg_pool3d(y[None,None],2,1,1),2,1)[0,0]
    valid=(x>0).float()
    low=tent(x)/tent(valid).clamp_min(1./64.)
    return (x+1.5*(x-low)).clamp_(1.,255.)*valid


class Detector:
    def __init__(self,ink,other,depth,surface,device):
        self.dev=torch.device(device)
        self.mixed=self.dev.type=='cuda' and torch.cuda.get_device_capability(self.dev)[0]>=8
        self.ink=ink.eval().requires_grad_(False)
        self.other=other.eval().requires_grad_(False)
        self.surface=surface.eval().requires_grad_(False)
        self.depth=depth.eval().requires_grad_(False)
        self.grid=8
        self.tile=256
        self.step=4
        self.smax=96
        self.batch=8
        self.iters=8
        self.cg=30
        self.smooth=4.
        self.anch=.03
        self.lam=.05

    def frame(self,ct,outward):
        # Use the same physical axes for every scroll. Only the axis direction is supplied.
        n,q=geometry.sheet_normals(ct)
        if not bool((q>0).any()):return None
        axis=torch.as_tensor(outward,device=self.dev,dtype=torch.float32).reshape(3)
        if not torch.isfinite(axis).all()or axis.norm()<1.e-7:raise ValueError('invalid axis')
        tensor=torch.einsum('azyx,bzyx,zyx->ab',n,n,q)
        w=torch.linalg.eigh(tensor.cpu().double())[1][:,-1].float().to(self.dev)
        w=w if (w@axis)>=0 else -w
        up=torch.tensor([1.,0.,0.]if abs(float(w[0]))<.999 else [0.,1.,0.],device=self.dev)
        v=F.normalize(-up+(up@w)*w,dim=0)
        u=F.normalize(torch.linalg.cross(w,v),dim=0)
        pos,heights=geometry.Lift.heights(self,n,q,u,v,w,ct.shape[0],None,0.)
        h=F.interpolate(heights[:,None],size=(self.tile,)*2,mode='bilinear',align_corners=False)[:,0]
        return u,v,w,h


    def ink_maps(self,reader,raw,valid):
        z=geometry.fast_mad(raw,valid)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.mixed):
            # Reflection and reflection plus 180 degrees. Undo before averaging.
            a=reader(z.flip(-1)).float().sigmoid().flip(-1)
            b=reader(z.flip(-2)).float().sigmoid().flip(-2)
        return .5*(a+b)

    def chart_fields(self,ct,axes):
        u,v,w,h=axes
        T=self.tile
        sz=ct.shape[0]
        coord=torch.arange(T,device=self.dev)+.5-T*.5
        y,x=torch.meshgrid(coord,coord,indexing='ij')
        origin=x[...,None]*u+y[...,None]*v
        hy,hx=torch.gradient(h,dim=(1,2))
        inv=torch.rsqrt(1.+hx.square()+hy.square())
        offsets=torch.arange(-depth_net.RAYS,depth_net.RAYS+1,device=self.dev,dtype=torch.float32)
        M=offsets.numel()
        S=len(h)
        detail=enhanced_ct(ct)
        features=torch.zeros_like(h)
        paired=torch.zeros_like(h)
        mask=torch.zeros_like(h)
        prox=torch.zeros(S,2*depth_net.RAD+1,T,T,device=self.dev)
        for start in range(0,S,self.batch):
            a=slice(start,start+self.batch)
            heights=h[a];b=len(heights)
            n=(w-hx[a,...,None]*u-hy[a,...,None]*v)*inv[a,...,None]
            c=origin+heights[...,None]*w
            uvw=c[:,None]+offsets[None,:,None,None,None]*n[:,None]
            grid=(uvw/(sz*.5)).flip(-1).reshape(1,b*M,T,T,3)
            sampled=F.grid_sample(ct[None,None],grid,mode='bilinear',padding_mode='border',align_corners=False)
            rays=sampled.reshape(b,M,T,T)
            good=(uvw.abs().amax(-1)<=(sz-1)*.5)&(rays>0)
            if not bool((good.float().mean((1,2,3))>.02).any()):continue
            z=local_ct(rays,good)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.mixed):
                scores=self.depth(z).float().sigmoid()
            prox[a]=scores*good[:,8:17]
            # The ink reader was trained in verso-to-recto order, opposite the depth scorer.
            input_good=good[:,4:21].flip(1)
            mask[a]=(input_good.float().mean(1)>.5).float()
            # Shift toward the inner side by one voxel. Supports, depth and
            # the second reader always use the unmodified scan.
            enhanced=F.grid_sample(detail[None,None],grid,mode='bilinear',
                                   padding_mode='border',align_corners=False).reshape(b,M,T,T)
            features[a]=self.ink_maps(self.ink,enhanced[:,3:20].flip(1),good[:,3:20].flip(1))*mask[a]
            inside=rays[:,2:19].flip(1)
            support=good[:,2:19].flip(1)
            paired[a]=self.ink_maps(self.other,inside,support)*mask[a]
        focus=.87*consensus(prox,mask,3)+.13*prox
        return features,mask,focus,inv,paired


    def columns(self,axes,fields):
        """Backproject ink with continuous recto offsets in camera coordinates."""
        _,_,_,h=axes
        ink,valid,prox,inv,paired=fields
        H,C,G,N=map(column,(h,ink,valid,inv))
        w=torch.arange(-self.smax-2,self.smax+3,device=self.dev,dtype=torch.float32)
        query=w.expand(H.shape[0],-1).contiguous()
        j=torch.searchsorted(H,query).clamp_(1,H.shape[1]-1)
        i=j-1
        s0=query-H.gather(1,i)
        s1=query-H.gather(1,j)
        a=(s0/(s0-s1).clamp_min(.001)).clamp_(0.,1.)
        mask=((s0>=0)&(s1<=0)).float()
        mix=lambda x:torch.lerp(x.gather(1,i),x.gather(1,j),a)*mask
        p=mix(C);weight=mix(G)
        f0=s0*N.gather(1,i)
        f1=s1*N.gather(1,j)
        def vote(r):
            x=stencil(r)
            a0=ray_value(x,i,f0);a1=ray_value(x,j,f1)
            return torch.lerp(a0,a1,a)
        surface=vote(prox)*mask
        smooth=smooth_depth(surface)
        peak=rolling_max(smooth,6)
        relative=((smooth+.025)/(peak+.025)).clamp(0,1)
        value=weight*(.08+.92*relative)
        layers=torch.stack([weight,p,mix(column(paired)),value])
        return layers.reshape(1,len(layers),self.tile,self.tile,len(w)).permute(0,1,4,2,3).contiguous()

    def voxel_grid(self,volume,axes,size):
        u,v,w,_=axes
        coord=torch.arange(size,device=self.dev)+.5-.5*size
        z,y,x=torch.meshgrid(coord,coord,coord,indexing='ij')
        points=torch.stack((z,y,x),-1)
        uwv=torch.stack((u,v,w),1)
        norm=torch.tensor([2/self.tile,2/self.tile,2/volume.shape[2]],device=self.dev)
        grid=((points@uwv)*norm)[None]
        return F.grid_sample(volume,grid,mode='bilinear',padding_mode='zeros',align_corners=False)[0]


    @torch.inference_mode()
    def __call__(self,ct,outward):
        if tuple(ct.shape)!=(256,256,256)or ct.dtype not in (np.dtype('u1'),torch.uint8):raise ValueError('one uint8 256-cube required')
        x=torch.as_tensor(ct,device=self.dev).float()
        axes=self.frame(x,outward) if bool((x>0).any())else None
        if axes is None:
            blank=torch.zeros_like(x)
            return blank,blank
        with torch.autocast('cuda',dtype=torch.float16,enabled=self.mixed):
            m7=self.surface(x[None])[0].float()
        if not torch.isfinite(m7).all():raise ArithmeticError('non-finite M7 surface prediction')
        fields=self.chart_fields(x,axes)
        values=self.columns(axes,fields)
        result=self.voxel_grid(values,axes,256)
        # Condition each reading on the coverage of this camera. All products
        # below are formed before the Gaussian overlap blend in volume.py.
        weight=result[0].clamp(0.,1.)
        raw,paired,firm=(result[1:]/weight.clamp_min(1.e-5)).clamp_(0.,1.).unbind(0)
        ink=.80*raw+.20*paired
        # Add a bounded chart vote where M7 gives a weak response.
        confidence=m7+(1.-m7)*(.5*firm.square())
        numerator=ink.square()*confidence*weight*(x>0)
        return numerator.minimum(weight),weight
