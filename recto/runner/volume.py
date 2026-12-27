"""MIT. Evaluate independent cubes, then Gaussian average into globally aligned chunks.

Execution groups change resource use only. Every scored voxel has the same eight
potential contributors in a full scan, a cropped request and a resumed run.
"""
import time,itertools
import numpy as np
import torch
from plan import blocks,section,groups,input_slab,make_tile,direction,gaussian,target_block

class Plane:
    def __init__(self,z,ys,xs,m,device,sink):
        self.z=z
        self.ys=ys;self.xs=xs
        self.todo={(y,x) for y in ys for x in xs if not sink.done((z,y,x))}
        self.acc=None
        if self.todo:
            self.acc=torch.zeros((len(ys),len(xs),2,m,m,m),device=device,dtype=torch.float32)
    def cell(self,y,x):
        if (y,x)in self.todo:return self.acc[y-self.ys.start,x-self.xs.start]
        return None
    def finish(self,m,bounds,sink):
        count=0
        for y,x in sorted(self.todo):
            k=(self.z,y,x)
            ink,weight=self.cell(y,x)
            local,output=target_block(k,bounds,m)
            p=ink[local]/weight[local].clamp_min(.001)
            v=torch.round(p*255.).clamp_(0.,255.).to(torch.uint8).contiguous().cpu().numpy()
            sink.put(k,output,v);count+=1
        sink.flush()
        self.acc=None
        return count

def contributions(planes,y,x,m):
    for iz,pl in enumerate(planes):
        if pl is None or not pl.todo:continue
        for dy,dx in ((0,0),(0,1),(1,0),(1,1)):
            buf=pl.cell(y+dy,x+dx)
            if buf is None:continue
            dims=tuple(slice(i*m,(i+1)*m)for i in (iz,dy,dx))
            yield buf,dims

@torch.inference_mode()
def stream(source,sink,model,control,requested=None,batch=6,m=128,device='cpu',log=50,interrupt=None):
    if not isinstance(m,int)or m<2 or m>128 or int(batch)<1:raise ValueError('invalid tile settings')
    if len(source.shape)!=3 or source.dtype!=np.dtype('uint8'):raise TypeError('expected a zyx uint8 array')
    if not (len(control)>0 and control.shape[1]==3 and np.isfinite(control).all() and np.all(np.diff(control[:,0])>0)):raise ValueError('centreline order')
    bounds=section(source.shape,requested)
    bz,by,bx=blocks(bounds,m)
    w=torch.as_tensor(gaussian(m),device=device)
    n=seen=blank=finished=0
    t0=time.monotonic()
    for ys,xs in itertools.product(groups(by.start,by.stop,batch),groups(bx.start,bx.stop,batch)):
        current=below=None
        for z in range(bz.start-1,bz.stop):
            if interrupt and interrupt():raise InterruptedError('requested a stop')
            upper=Plane(z+1,ys,xs,m,device,sink) if z+1<bz.stop else None
            pair=(current,upper)
            if not any(pl is not None and pl.todo for pl in pair):
                current=upper;below=None;continue
            if below is None:below=input_slab(source,z,ys,xs,m)
            above=input_slab(source,z+1,ys,xs,m)
            for y in range(ys.start-1,ys.stop):
                if interrupt and interrupt():raise InterruptedError('requested a stop')
                for x in range(xs.start-1,xs.stop):
                    targets=list(contributions(pair,y,x,m))
                    if not targets:continue
                    seen+=1
                    raw=make_tile(below,above,y-ys.start+1,x-xs.start+1,m)
                    if np.count_nonzero(raw)<raw.size*.05:
                        blank+=1
                        continue
                    # Everything that the model knows about this crop is here.
                    prob,cov=model(raw,direction(control,(z,y,x),m))
                    if tuple(prob.shape)!=raw.shape or cov.shape!=prob.shape:raise RuntimeError('invalid predictor output shape')
                    if prob.device!=w.device or cov.device!=w.device:raise ValueError('same device required for model and accumulator')
                    if not bool(torch.isfinite(prob).all()&torch.isfinite(cov).all()):raise ArithmeticError('nonfinite crop')
                    a=prob.float()*w
                    b=cov.float()*w
                    for cell,sl in targets:
                        cell[0].add_(a[sl]);cell[1].add_(b[sl])
                    n+=1
                    if log and (n==1 or n%log==0):
                        print('evaluated',n,'empty',blank,'written',finished,'seconds',round(time.monotonic()-t0,2),flush=True)
                    del a,b,prob,cov
            if current is not None:finished+=current.finish(m,bounds,sink)
            current=upper;below=above
    return dict(tiles=seen,evaluated=n,empty=blank,output_blocks=finished,seconds=time.monotonic()-t0)
