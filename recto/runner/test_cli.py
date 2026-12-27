"""Synthetic end-to-end test of public interfaces, including incomplete source rejection."""
from pathlib import Path
import tempfile,json,contextlib,io
import numpy as np
import zarr,torch
from infer import arguments,run,geometry,ROOT,Local,describe
from sources import catalogue
def smoke(w,device):
    def predict(raw,axis):
        assert raw.shape==(256,)*3 and abs(np.linalg.norm(axis)-1)<1.e-6
        a=torch.as_tensor(raw,device=device,dtype=torch.float32)
        return a/255.,torch.ones_like(a)
    return predict,{'identity':True}
def valid():
    root=ROOT.parent/'upstream'
    rows=catalogue(root)
    assert len(rows)==13
    for k in rows:
        c,meta=geometry(root,k,None,None)
        assert c[0,0]<=0 and c[-1,0]>=meta['shape'][0]-1
    with tempfile.TemporaryDirectory()as tmp:
        d=Path(tmp)
        axis=d/'axis.json';axis.write_text(json.dumps(dict(control_points=[dict(z=0,x=30,y=30)])))
        s=d/'ct.zarr';out=d/'out.zarr'
        a=zarr.open_group(str(s),mode='w').create_dataset('0',dtype='u1',shape=(117,116,115),chunks=(80,80,80),dimension_separator='/')
        rng=np.random.default_rng(71)
        raw=rng.integers(0,256,size=a.shape,dtype=np.uint8);a[:]=raw
        common=['--volume',str(s),'--umbilicus',str(axis),'--voxel-um','9.366','--device','cpu','--output',str(out),
                '--z','22:65','--x','0:57','--y','9:109','--log','0']
        try:geometry(root,None,axis,10.)
        except ValueError:pass
        else:raise AssertionError('accepted oversized physical CT')
        plan=run(arguments(common+['--plan']),smoke)
        assert plan['distinct_crops']==8 and not out.exists()
        report=run(arguments(common),smoke)
        assert report['verified']==1 and report['evaluated']==8
        actual=zarr.open_group(str(out),mode='r')
        assert actual.attrs['complete']
        vals=actual['0'][:]
        src=np.s_[22:65,9:109,0:57]
        np.testing.assert_array_equal(vals[src],raw[src])
        vals[src]=0;assert not vals.any()
        resumed=run(arguments(common+['--resume','--group','2']),smoke)
        assert resumed['evaluated']==0 and resumed['verified']==1
        changed=common.copy();changed[changed.index('22:65')]='22:66'
        try:run(arguments(changed+['--resume']),smoke)
        except ValueError:pass
        else:raise AssertionError('accepted changed ROI')
        (s/'0'/'0'/'0'/'0').unlink()
        try:Local(s)[0:10,0:10,0:10]
        except FileNotFoundError:pass
        else:raise AssertionError('accepted missing CT')
        assert not Local(s,True)[0:10,0:10,0:10].any()
if __name__=='__main__':
    with contextlib.redirect_stdout(io.StringIO()):valid()
    print('CLI OK. 13 scans, physical sizes, 8-crop identity, ROI, resume and missing chunks.')
