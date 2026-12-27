"""MIT. Deterministic overlap plan. Each crop only contributes to its eight output blocks."""
from dataclasses import dataclass
import numpy as np
from itertools import product

def groups(start,end,size):
    if size<1 or end<=start:raise ValueError('invalid range or group')
    for a in range(start,end,size):
        yield range(a,min(a+size,end))

def section(shape,bounds):
    if len(shape)!=3 or min(shape)<=0:raise ValueError('input shape')
    if bounds is None:return tuple((0,int(n))for n in shape)
    if len(bounds)!=3:raise ValueError('three (start,stop) pairs in zyx order required')
    request=tuple((int(a),int(b))for a,b in bounds)
    if not all(0<=a<b<=n for (a,b),n in zip(request,shape)):raise ValueError('empty or out of range')
    return request

def blocks(bounds,m):
    return tuple(range(a//m,(b+m-1)//m) for a,b in bounds)

def target_block(k,bounds,m):
    """Compute output slices in global and block-local coordinates."""
    src=[];dst=[]
    for b,(lo,hi)in zip(k,bounds):
        a=b*m
        begin=max(a,lo);end=min(hi,a+m)
        if begin>=end:raise ValueError('block outside requested interval')
        src.append(slice(begin-a,end-a))
        dst.append(slice(begin,end))
    return tuple(src),tuple(dst)

def direction(control,k,m):
    z,y,x=(v*m+m for v in k)
    cy=np.interp(z,control[:,0],control[:,1])
    cx=np.interp(z,control[:,0],control[:,2])
    v=np.asarray([0.,y-cy,x-cx])
    n=np.linalg.norm(v)
    return v/n if n>1. else np.array([0.,0.,1.])

def input_slab(source,bz,ys,xs,m):
    """One 128-voxel thick slab surrounded by one output block of lateral context."""
    out=np.zeros((m,(len(ys)+2)*m,(len(xs)+2)*m),'u1')
    src=[];dst=[]
    for begin,n,full in zip((bz*m,(ys.start-1)*m,(xs.start-1)*m),out.shape,source.shape):
        a,b=max(begin,0),min(full,begin+n)
        if a>=b:return out
        src.append(slice(a,b))
        dst.append(slice(a-begin,b-begin))
    out[tuple(dst)]=source[tuple(src)]
    return out

def make_tile(lower,upper,y,x,m):
    a=slice(y*m,(y+2)*m);b=slice(x*m,(x+2)*m)
    return np.concatenate((lower[:,a,b],upper[:,a,b]),axis=0)

def gaussian(m):
    offsets=np.arange(2*m,dtype=np.float32)-m+.5
    d=offsets**2
    r=d[:,None,None]+d[None,:,None]+d[None,None,:]
    return np.maximum(1.e-3,np.exp(-.5*r/(3*m/8)**2))
