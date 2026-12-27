"""MIT. Sample independent CT rays and supervise signed distance to a traced recto."""
from depth_net import *
from context_net import local_ct
import math,json
SIDE=64
XYZ=56
class Frames:
    def __init__(self,records,volumes,frames,heights,device):
        self.rows=records
        self.device=device
        self.options={'normalization':'original','exact':False,'direction_loss':0.}
        self.frame=torch.as_tensor(frames,device=device,dtype=torch.float)
        self.depth=torch.as_tensor(heights,device=device,dtype=torch.float)
        self.raw=torch.as_tensor(volumes,device=device,dtype=torch.uint8)
        n=len(records)
        assert self.frame.shape==(n,3,3) and self.depth.shape==(n,SIDE,SIDE) and self.raw.shape==(n,2*XYZ,2*XYZ,2*XYZ)
        axis=torch.arange(SIDE,dtype=torch.float32,device=device)-.5*(SIDE-1)
        v,u=torch.meshgrid(axis,axis,indexing='ij')
        self.u=u[None];self.v=v[None]
        self.s=torch.arange(-RAYS,RAYS+1,dtype=torch.float32,device=device)[None,:,None,None]
        self.o=torch.arange(-RAD,RAD+1,dtype=torch.float32,device=device)[None,:,None,None]
    @staticmethod
    def load(base,part,device):
        index=json.loads((base/part/'geometry.json').read_text())
        info=json.loads((base/'dataset.json').read_text())
        detail=next(q for q in info if q['part']==part)
        path=base/'set'/(part+'.npy')
        assert detail['raw']==sha(path)
        assert detail['manifest']==sha(base/part/'geometry.json')
        assert index['digest']==detail['geometry']==sha(base/part/'geometry.npz')
        raw=np.load(path,allow_pickle=False,mmap_mode='c')
        with np.load(base/part/'geometry.npz',allow_pickle=False)as h:
            return Frames(index['atlas_rows'],raw,h['frame'],h['depth'],device)
    def __len__(self):return len(self.rows)
    @torch.no_grad()
    def sample(self,idx,gen,train=False,flip=.1,adapt=.7):
        dev=self.device
        b=len(idx);u=self.u;v=self.v
        rnd=lambda *s:torch.rand(*s,generator=gen,device=dev)
        spread=lambda a:(rnd(b,1,1)*2-1)*a
        f=self.frame.index_select(0,idx)
        dep=self.depth.index_select(0,idx)
        observed=dep.isfinite()
        dep=dep.nan_to_num()
        # Independent planar offset and slope errors. Validation has no teacher-dependent correction.
        center=spread(6.5 if train else 3.95)
        h=center+spread(.15 if train else .065)*u+spread(.15 if train else .065)*v
        if train:
            # Simulate the slowly varying surfaces fitted by the crop-local solver.
            lp=lambda x:F.avg_pool2d(x[:,None],17,1,8,count_include_pad=False)[:,0]
            low=lp(dep)/lp(observed.float()).clamp_min(.1)
            amt=rnd(b,1,1)
            h=h+torch.where(amt<adapt,amt/max(adapt,.001),0.)*low
            bend=F.interpolate(2*rnd(b,1,4,4)-1,size=(SIDE,SIDE),mode='bicubic',align_corners=False)[:,0]
            h=h+bend*1.3
        gv,gu=torch.gradient(h,dim=(1,2))
        inv=torch.rsqrt(1+gu.square()+gv.square())
        # Axial offset at the chart centre. The first-order projection is used only for supervision.
        d=(dep-h)*inv
        # Intersect a sloping ray with the true surface by fixed-point updates. Invalid and
        # nonconverged targets are masked. The camera samples the CT directly, never the mesh.
        if not train or self.options['exact']:
            safe=observed.clone()
            for _ in range(4):
                xy=torch.stack((u-gu*inv*d,v-gv*inv*d),-1)*(2/SIDE)
                adj=F.grid_sample(torch.stack((dep,observed.float()),1),xy,align_corners=False)
                new=(adj[:,0]-h)/inv
                safe&=adj[:,1]>.999
                diff=(new-d).abs()
                d=new
            observed=safe&(diff<.1)
        c=torch.stack((u.expand_as(h),v.expand_as(h),h),-1)
        n=torch.stack((-gu*inv,-gv*inv,inv),-1)
        xyz=(c[:,None]+self.s[...,None]*n[:,None]).reshape(b,-1,3)
        q=torch.bmm(xyz,f).reshape(b,2*RAYS+1,SIDE,SIDE,3)
        q=((q+.5)/XYZ).flip(-1)
        volume=self.raw.index_select(0,idx)[:,None].float()
        rays=F.grid_sample(volume,q,mode='bilinear',padding_mode='zeros',align_corners=False)[:,0]
        valid=(rays>0)&(q.abs().amax(-1)<(1.-.5/XYZ))
        visible=observed&(valid[:,RAYS-4:RAYS+5].float().mean(1)>.8)
        if train:
            neg=rnd(b,1,1)<flip
            rays=torch.where(neg[:,None],rays.flip(1),rays)
            valid=torch.where(neg[:,None],valid.flip(1),valid)
            d=torch.where(neg,-d,d)
            noise=torch.randn(rays.shape,device=dev,generator=gen)
            rays=(rays+noise*rnd(b,1,1,1)*3.5).clamp(0,255)
        inp=(local_ct if self.options['normalization']=='local' else normalize)(rays,valid)
        if train:
            for axis in (-1,-2):
                flipx=rnd(b,1,1)<.5
                inp=torch.where(flipx[:,None],inp.flip(axis),inp)
                visible=torch.where(flipx,visible.flip(axis),visible)
                d=torch.where(flipx,d.flip(axis),d)
        return inp.contiguous(memory_format=torch.channels_last),d,visible,rays
    def loss(self,logit,d,mask,sigma):
        err=(self.o-d[:,None]).abs()
        valid=mask[:,None]&(err<7.)
        target=torch.exp((-.5/sigma**2)*err.square())
        ce=F.binary_cross_entropy_with_logits(logit.float(),target,reduction='none')
        # No negative label is supplied outside the small neighbourhood of a known surface.
        loss=(ce*valid).sum()/valid.sum().clamp_min(1)
        beta=self.options['direction_loss']
        if beta>0.:
            # Compare only plausible depths. A large uncertainty in the observed
            # location does not turn the far part of the ray into a negative.
            ok=mask&(d.abs()<=3.9)
            y=target*valid
            y=y/y.sum(1,keepdim=True).clamp_min(1.e-6)
            q=F.log_softmax(logit.float().masked_fill(~valid,-1.e3),dim=1)
            conditioned=(y*(y.clamp_min(1.e-7).log()-q)).sum(1)
            loss=loss+beta*(conditioned*ok).sum()/ok.sum().clamp_min(1)
        return loss
def batch_summary(errors,valid):
    good=valid.float()
    return torch.stack([(good*errors).sum((1,2)),(good*(errors<=1)).sum((1,2)),(good*(errors<=2)).sum((1,2)),good.sum((1,2))],-1)
@torch.inference_mode()
def evaluate(net,state,batch,amp=True,seed=81741,reps=3):
    net.eval()
    gen=torch.Generator(device=state.device).manual_seed(seed)
    allvals=[]
    scope=torch.arange(len(state),device=state.device)
    for _ in range(reps):
        part=[]
        for idx in scope.split(batch):
            x,d,good,raw=state.sample(idx,gen)
            mask=good&(d.abs()<=4.)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=amp):
                logit=net(x)
            pr=logit.float()
            p=pr.sigmoid()
            mx=pr.argmax(1)-RAD
            refined=(state.o*p.square()).sum(1)/p.square().sum(1).clamp_min(1.e-5)
            peak=raw[:,RAYS-RAD:RAYS+RAD+1].argmax(1)-RAD
            errors=[d.abs(),(peak-d).abs(),(mx-d).abs(),(refined-d).abs()]
            part.append(torch.stack([batch_summary(x,mask)for x in errors],1))
        allvals.append(torch.cat(part,0))
    nums=torch.stack(allvals).double().sum(0).cpu().numpy()
    assert np.isfinite(nums).all()
    tags=['origin','ct_max','score_max','local_mean']
    seen=np.asarray([row['scroll']for row in state.rows])
    def digest(v):
        counts=v[...,3]
        good=counts>0
        out={}
        for j,key in enumerate(tags):
            ok=good[:,j]
            if not ok.any():continue
            metrics=(v[ok,j,:3]/counts[ok,j,None]).mean(0)
            out[key]=dict(zip(('mae','within1','within2'),map(float,metrics)))
            out[key]['patches']=int(ok.sum())
            out[key]['rays']=int(counts[:,j].sum())
        return out
    return dict(all=digest(nums),by_source={str(t):digest(nums[seen==t])for t in sorted(set(seen))})
