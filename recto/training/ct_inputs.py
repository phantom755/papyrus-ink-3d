"""Prepare public raw CT rays for depth-only training. MIT. Does not redistribute scans.
Each training cube is specified by its half-open bounds in native full-resolution voxels.
Fetches individual public S3 chunks only after checking identifiers and source geometry.
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import requests,json,numpy as np,hashlib,time,threading
from depth_net import sha

FIT={'0009B','0139','0175A','0175B','0306B','0490A','0490B','0846A','0846B'}
VALID={'0483A','0483B','0814'}
REJECT={'0125','0191','0211','0257','0268','0358','0800','0813','0826','1203','1218','1447','1545'}
assert not FIT&VALID and not REJECT&(FIT|VALID)
ROOT='https://vesuvius-challenge-open-data.s3.amazonaws.com/'
R=56
cache=threading.local()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def bounds(r):
    c=np.asarray(r['centre_xyz'][::-1],dtype='i')
    return c-R,c+R
def lookup(r):
    lo,hi=bounds(r)
    return [(r['scroll'][5:],k)for k in product(*(range(int(a)//128,(int(b)+127)//128)for a,b in zip(lo,hi)))]
def name(a):
    t,k=a
    return t+'/c%03d_%03d_%03d.raw'%tuple(k)
def verify(split,base):
    assert split in ('fit','validation')
    src=base/split
    z=read(src/'geometry.json')
    assert z['revision']=='fabd0c5496d5584a5f4c5783ee60d471198e182f'and z['side']==64
    assert z['digest']==sha(src/'geometry.npz')
    headers=read(base/'ct-index.json')
    rows=z['atlas_rows']
    used=set()
    for r in rows:
        t=r['scroll'][5:]
        assert t in (FIT if split=='fit' else VALID)and t not in REJECT
        assert r['split']==split and r['3DINK_PRIZE_ALLOWED'] is True and r['id']not in used
        assert r['scan'].startswith(ROOT+'PHerc'+t+'/volumes/')and r['scan'].endswith('masked.zarr/0')
        assert headers['sources'][t]['scan']==r['scan']and r['scroll']=='PHerc'+t
        center=r['centre_xyz']
        assert len(center)==3 and all(type(x)is int for x in center)
        lo,hi=bounds(r)
        assert min(lo)>=0 and np.all(hi<=np.asarray(headers['sources'][t]['shape']))
        assert r['id']==r['scroll']+'-x%05d-y%05d-z%05d'%tuple(center)
        used.add(r['id'])
    return headers,rows
def get(a,headers,root,online):
    t,k=a
    f=root/name(a)
    d=headers['blocks'][name(a)]
    if f.is_file()and f.stat().st_size==128**3 and sha(f)==d:return
    if not online:raise FileNotFoundError(name(a))
    prefix=headers['sources'][t]['scan'].replace('.s3.amazonaws.com/','.s3.us-east-1.amazonaws.com/')
    u=prefix+'/'+'/'.join(map(str,k))
    if not hasattr(cache,'requests'):
        cache.requests=requests.Session()
        cache.requests.headers.update({'User-Agent':'Papyrus-Ink-3D-public-depth/1.0'})
    for trial in range(6):
        try:
            with cache.requests.get(u,stream=True,timeout=(8,30))as res:
                res.raise_for_status()
                b=res.raw.read(128**3+1)
            if len(b)!=128**3 or hashlib.sha256(b).hexdigest()!=d:raise ValueError('source checksum')
            tmp=f.with_suffix('.part')
            tmp.write_bytes(b);tmp.replace(f)
            return
        except (ValueError,requests.RequestException,OSError) as e:
            if trial>=5:raise RuntimeError('public CT unavailable '+name(a))from e
            time.sleep(2**trial)
def cube(r,root):
    lo,hi=bounds(r)
    result=np.empty((2*R,)*3,'u1')
    for t,k in lookup(r):
        a=128*np.array(k)
        u=np.maximum(lo,a);v=np.minimum(hi,a+128)
        ix=lambda o:tuple(slice(i,j)for i,j in zip(u-o,v-o))
        result[ix(lo)]=np.fromfile(root/name((t,k)),dtype='u1').reshape((128,)*3)[ix(a)]
    return result
def assemble(split,base,raw,output,online=True,threads=8):
    hdr,rows=verify(split,base)
    tasks=sorted({k for r in rows for k in lookup(r)})
    for t in {t for t,k in tasks}:(raw/t).mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    print('preparing',split,len(rows),'cubes',len(tasks),'chunks',flush=True)
    with ThreadPoolExecutor(max_workers=threads)as ex:
        for i,_ in enumerate(ex.map(lambda a:get(a,hdr,raw,online),tasks),1):
            if i%400==0 or i==len(tasks):
                print('verified',split,i,len(tasks),round(time.monotonic()-start,1),flush=True)
    output.mkdir(exist_ok=True,parents=True)
    path=output/(split+'.npy')
    dst=np.lib.format.open_memmap(path,'w+',np.uint8,(len(rows),2*R,2*R,2*R))
    with ThreadPoolExecutor(max_workers=min(threads,4))as ex:
        for j in range(0,len(rows),96):
            for i,v in enumerate(ex.map(lambda r:cube(r,raw),rows[j:j+96]),j):
                dst[i]=v
            if j%480==0:print('building',split,j,flush=True)
    dst.flush()
    del dst
    result={'part':split,'rows':len(rows),'raw':sha(path),'manifest':sha(base/split/'geometry.json'),
            'geometry':sha(base/split/'geometry.npz'),'chunks':len(tasks),'seconds':time.monotonic()-start}
    print('assembled',split,len(rows),round(result['seconds'],2),flush=True)
    return result
if __name__=='__main__':
    base=Path(__file__).resolve().parent
    report=[assemble(s,base,base/'raw',base/'set') for s in ('fit','validation')]
    (base/'dataset.json').write_text(json.dumps(report,indent=2))
