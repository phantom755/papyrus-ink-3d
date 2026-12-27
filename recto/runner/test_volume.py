"""Numerical and filesystem integration tests use asymmetric synthetic CT, with no external data."""
from pathlib import Path
from itertools import product
import numpy as np,torch,zarr,tempfile
from output import InkVolume
from volume import stream
from plan import blocks,gaussian,direction

M=8
SH=(31,43,27)
CTRL=np.array([[0,19,15],[15,21,11],[30,22,10]],float)
FULL=tuple((0,n)for n in SH)
INNER=((3,26),(10,42),(5,21))
def fixture():
    rng=np.random.default_rng(7184)
    q=rng.integers(1,250,size=SH,dtype=np.uint8)
    q[:6,:18,:18]=0
    return q
def local(raw,axis):
    x=torch.tensor(raw,dtype=torch.float32)
    zz,yy,xx=torch.meshgrid(*(torch.linspace(.1,.9,2*M),)*3,indexing='ij')
    factor=.1*float(axis[1])+.12*float(axis[2])+.5+.025*x.mean()/255.
    cov=.2+.5*zz+.05*xx
    return (x/255.*factor+.1*yy+.05*xx).clamp(0,1)*cov,cov
def oracle(q):
    a=np.zeros(SH,'f');d=np.zeros_like(a)
    padded=np.pad(q,[(M,2*M)]*3)
    w=gaussian(M)
    for k in product(*(range(-1,(n+M-1)//M)for n in SH)):
        idx=tuple(slice((v+1)*M,(v+3)*M)for v in k)
        cube=padded[idx]
        if np.count_nonzero(cube)<cube.size*.05:continue
        ink,wt=local(cube,direction(CTRL,k,M))
        dst=tuple(slice(max(0,v*M),min(n,v*M+2*M))for v,n in zip(k,SH))
        src=tuple(slice(s.start-v*M,s.stop-v*M)for v,s in zip(k,dst))
        a[dst]+=(ink.numpy()*w)[src]
        d[dst]+=(wt.numpy()*w)[src]
    return np.rint(255*a/np.maximum(.001,d)).astype('u1')
def run(root):
    q=fixture();truth=oracle(q)
    cfg={'weights':'synthetic','axis':'mock'}
    for i,(bb,chunk) in enumerate([(FULL,3),(INNER,2),(INNER,1),(INNER,7)]):
        path=root/f'example-{i}.zarr'
        sel=tuple(slice(a,b)for a,b in bb)
        expected=np.zeros_like(q);expected[sel]=truth[sel]
        with InkVolume(path,SH,bb,cfg,m=M)as sink:
            result=stream(q,sink,local,CTRL,bb,chunk,M,log=0)
            assert result['output_blocks']==sink.verify()
            diff=np.abs(sink.array[:].astype('i')-expected)
            assert diff.max()<=1 and diff.mean()<1.e-4,(diff.max(),diff.mean())
        arr=zarr.open_group(str(path),mode='r')
        assert arr.attrs['complete']
        with InkVolume(path,SH,bb,cfg,True,m=M)as sink:
            res=stream(q,sink,local,CTRL,bb,chunk+1,M,log=0)
            assert res['evaluated']==0 and res['output_blocks']==0
            sink.verify()
        try:
            with InkVolume(path,SH,bb,dict(weights='changed'),True,m=M):pass
        except ValueError:pass
        else:raise AssertionError('source mismatch accepted')
        k=tuple(t.start for t in blocks(bb,M))
        damaged=path/'0'/str(k[0])/str(k[1])/str(k[2])
        assert damaged.exists()
        damaged.write_bytes(b'not a chunk')
        with InkVolume(path,SH,bb,cfg,True,m=M) as sink:
            res=stream(q,sink,local,CTRL,bb,chunk,M,log=0)
            assert res['output_blocks']==1
            sink.verify()
            assert abs(sink.array[:].astype('i')-expected).max()<=1
        print('bounds, tiling, resume, damage recovery',i,'OK',flush=True)
    path=root/'interrupted.zarr'
    ran=0
    def stop():
        nonlocal ran
        ran+=1
        return ran>12
    try:
        with InkVolume(path,SH,FULL,cfg,m=M) as sink:stream(q,sink,local,CTRL,FULL,2,M,log=0,interrupt=stop)
    except InterruptedError:pass
    else:raise AssertionError('interrupt not honored')
    assert not zarr.open_group(str(path),mode='r').attrs['complete']
    with InkVolume(path,SH,FULL,cfg,True,m=M)as sink:
        stream(q,sink,local,CTRL,FULL,4,M,log=0)
        sink.verify()
        assert abs(sink.array[:].astype('i')-truth).max()<=1
    print('interrupted plane recovery OK',flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as d:run(Path(d))
