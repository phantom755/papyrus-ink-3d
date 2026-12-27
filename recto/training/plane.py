"""ATLAS-15k public recto coordinates to camera frames and depth targets. MIT.
Input is geometry only. The atlas is never available to inference.
"""
import numpy as np
from scipy.spatial import Delaunay, QhullError
from pathlib import Path
import json,hashlib
SIDE=64
V,U=np.mgrid[:SIDE,:SIDE]-(SIDE-1)*0.5
UV=np.column_stack((U.ravel(),V.ravel()))
def unit(x):
    return x/np.maximum(1.e-12,np.linalg.norm(x,axis=-1,keepdims=True))
def target(g,ctr,shape):
    # All coordinates in this file are z,y,x. Grid values are relative to the rounded centre.
    center=np.asarray(ctr,dtype='d')
    y=np.asarray(g,dtype='d')-center
    keep=np.isfinite(y).all(-1)&(np.max(abs(y),-1)<60)
    prox=keep&(np.linalg.norm(y,axis=-1)<15)
    if prox.sum()<30:return None
    m=y[prox]
    eig,b=np.linalg.eigh(np.cov(m.T))
    if eig[0]>.25*eig[1] or eig[1]<4:return None
    n=b[:,0]
    radial=center-.5*np.asarray(shape)
    radial[0]=0.
    # Sign is just a convention. During training either orientation can be shown.
    n*=1 if n@radial>=0 else -1
    va=np.array([-1.,0.,0.]) if abs(n[0])<.96 else np.array([0.,1.,0.])
    v=unit(va-(n@va)*n)
    u=unit(np.cross(n,v))
    frame=np.stack([u,v,n])
    pj=y@frame.T
    ok=keep&(np.max(np.abs(pj[...,:2]),-1)<40)&(np.abs(pj[...,2])<31)
    pts=pj[ok]
    if len(pts)<220:return None
    try:tri=Delaunay(pts[:,:2])
    except QhullError:return None
    fi=tri.find_simplex(UV)
    a=tri.transform[fi]
    st=np.einsum('nij,nj->ni',a[:,:2,:],UV-a[:,2,:])
    bary=np.column_stack((st,1-st.sum(-1)))
    pp=pts[tri.simplices[fi]]
    # Reject folds, holes and interpolations across non-neighbouring mesh triangles.
    mrc=np.stack(np.where(ok),-1)[tri.simplices[fi]]
    ij=np.max(np.ptp(mrc,axis=1),-1)
    maxgap=np.max(np.linalg.norm(pp-np.roll(pp,1,axis=1),axis=-1),axis=1)
    d=np.sum(pp[:,:,2]*bary,axis=1)
    good=(fi>=0)&(maxgap<6)&(ij<=2)&(abs(d)<21)&np.isfinite(d)
    if good.sum()<SIDE**2*.33:return None
    # NaN means unobserved and cannot be used as a negative or positive.
    d[~good]=np.nan
    return frame.astype('f'),d.reshape(SIDE,SIDE).astype('f')
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def assemble(rows,root,grid_sha,sources,dest):
    dest=Path(dest)
    valid=[];frames=[];deps=[];missing=[]
    for r in rows:
        t=r['scroll'][5:]
        assert r['3DINK_PRIZE_ALLOWED'] is True and r['scan']==sources[t]['scan']
        path=root/(r['id']+'.npy')
        assert sha(path)==grid_sha[r['id']]
        mesh=np.load(path,allow_pickle=False)
        assert mesh.shape==(81,81,3) and mesh.dtype==np.float32
        x=target(mesh,r['centre_xyz'][::-1],sources[t]['zarr']['shape'])
        if x is None:
            missing.append(r['id']);continue
        if len(valid)%200==0:print('projection',len(valid),len(missing),'rejected',flush=True)
        valid.append({k:r[k]for k in ('id','scroll','scan','centre_xyz','split','3DINK_PRIZE_ALLOWED')})
        frames.append(x[0]);deps.append(x[1])
    dest.mkdir(exist_ok=True,parents=True)
    gf=dest/'geometry.npz'
    dep=np.stack(deps)
    np.savez_compressed(gf,frame=np.stack(frames),depth=dep)
    meta=dict(version=1,source='Qualzz20/ATLAS-15k',revision='fabd0c5496d5584a5f4c5783ee60d471198e182f',
              side=SIDE,atlas_rows=valid,rejected=missing,digest=sha(gf))
    (dest/'geometry.json').write_text(json.dumps(meta,indent=2))
    print('depth targets',len(frames),'invalid grids',len(missing),'valid fraction',np.isfinite(dep).mean(),'q95',np.nanquantile(np.abs(dep),.95),'bytes',gf.stat().st_size,flush=True)
    return meta
