"""MIT. Predeclared variants of a geometry-only recto scorer."""
import json,time,math,copy,os,sys
from rays2 import *
from context_net import build,restore
BASE=Path(__file__).resolve().parent
# Same training data, independent initializations. No ink signal is used for fitting or selection.
RUNS=[
  dict(key='more',network='compact',width=48,normalization='original',exact=False,direction_loss=0.,steps=18000,batch=20,seed=72977,lr=.0018,sigma=1.06,flip=.1,adapt=.82),
  dict(key='range',network='context',width=40,normalization='original',exact=True,direction_loss=0.,steps=18000,batch=20,seed=9371,lr=.0015,sigma=1.06,flip=.1,adapt=.72),
  dict(key='local',network='context',width=48,normalization='local',exact=True,direction_loss=.13,steps=22000,batch=20,seed=82071,lr=.0015,sigma=1.03,flip=.06,adapt=.63),
  dict(key='field',network='context',width=64,normalization='local',exact=True,direction_loss=.08,steps=28000,batch=20,seed=49367,lr=.00115,sigma=.91,flip=.02,adapt=.45),
]
def write(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False))
    tmp.replace(p)
def train(fit,valid,conf,dest,device='cuda',amp=True):
    start=time.monotonic()
    key=conf['key'];width=conf['width']
    torch.manual_seed(conf['seed'])
    g=torch.Generator(device=device).manual_seed(conf['seed']+23)
    fit.options=valid.options=conf
    net=build(conf).to(device,memory_format=torch.channels_last).train()
    smooth=copy.deepcopy(net).requires_grad_(False).eval()
    batch=conf['batch']
    lr=conf['lr'];N=conf['steps']
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.012)
    best=-1;history=[];result=dict(config=conf,history=history,parameters=sum(p.numel()for p in net.parameters()))
    print('training',key,N,result['parameters'],'params',flush=True)
    with torch.no_grad():
        psrc=[q for q in net.state_dict().values() if q.is_floating_point()]
        pdst=[q for q in smooth.state_dict().values() if q.is_floating_point()]
    for step in range(1,N+1):
        lrate=lr*min(1.,step/140.)*(.06+.94*math.cos(.5*math.pi*step/N)**2)
        opt.param_groups[0]['lr']=lrate
        idx=torch.randint(len(fit),(batch,),generator=g,device=device)
        x,d,valid_depth,_=fit.sample(idx,g,True,conf['flip'],conf['adapt'])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=amp):
            logits=net(x)
        loss=fit.loss(logits,d,valid_depth,conf['sigma'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        with torch.no_grad():
            alpha=max(.016,2./(step+1))
            torch._foreach_lerp_(pdst,psrc,alpha)
        if step==1 or step%500==0:
            value=float(loss.detach())
            assert math.isfinite(value)
            print(key,'step',step,'of',N,'loss',round(value,5),'seconds',round(time.monotonic()-start,1),flush=True)
            if (dest/'STOP').exists():raise KeyboardInterrupt('requested')
        if step==N or step%4000==0 or step==1500:
            result_at=evaluate(smooth,valid,batch,amp=amp)
            # Equal source weighting. Higher subvoxel precision is the primary criterion.
            rank=float(np.mean([.6*v['local_mean']['within1']+.4*v['local_mean']['within2']for v in result_at['by_source'].values()]))
            current=dict(step=step,selection=rank,validation=result_at)
            history.append(current)
            print('validation',key,step,round(rank,6),'voxels',round(result_at['all']['local_mean']['mae'],4),flush=True)
            if rank>best:
                best=rank;result.update(best_step=step,selection=rank,sha=save_weights(dest/(key+'.npz'),smooth))
    restored=restore(dest/(key+'.npz'),result['sha'],conf,device)
    result['check']=evaluate(restored,valid,batch,amp=amp,seed=91541,reps=4)
    result['seconds']=time.monotonic()-start
    return result
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    device='cuda'
    assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    fit=Frames.load(BASE,'fit',device)
    valid=Frames.load(BASE,'validation',device)
    info=dict(version=2,device=torch.cuda.get_device_name(0),torch=str(torch.__version__),data=json.loads((BASE/'dataset.json').read_text()),
              source={p:sha(BASE/p)for p in ('depth_net.py','rays2.py','fit2.py','context_net.py','ct_inputs.py','ct-index.json')},models={})
    print('ready',len(fit),len(valid),flush=True)
    for c in RUNS:
        r=train(fit,valid,c,BASE,device)
        info['models'][c['key']]=r
        write(BASE/'progress.json',info)
        print('saved',c['key'],r['best_step'],round(r['selection'],5),flush=True)
    info['selected']=max(info['models'],key=lambda k:info['models'][k]['selection'])
    write(BASE/'result.json',info)
    print('selected',info['selected'],flush=True)
if __name__=='__main__':main()
