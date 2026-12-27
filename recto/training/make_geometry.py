"""MIT. Reconstruct public depth supervision from a pinned ATLAS-15k release.
Reads only the named geometry records. Never loads ink, model predictions or a
volume of a competition target. Use without Python's -O option.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys,time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from plane import assemble,sha
HERE=Path(__file__).resolve().parent
FIT={'0009B','0139','0175A','0175B','0306B','0490A','0490B','0846A','0846B'}
VALID={'0483A','0483B','0814'}
RESERVED={'0125','0191','0211','0257','0268','0358','0800','0813','0826','1203','1218','1447','1545'}
def read(p):return json.loads(p.read_text(encoding='utf8'))
def download(file,d,meta):
    expected=d['sha256']
    if file.exists():
        if file.stat().st_size!=d['size'] or sha(file)!=expected:raise ValueError('bad cached shard '+file.name)
        return
    url='https://huggingface.co/datasets/'+meta['corpus']+'/resolve/'+meta['rev']+'/'+d['path']
    part=file.with_suffix('.partial')
    for attempt in range(4):
        try:
            with requests.get(url,timeout=(12,80),stream=True)as resp:
                resp.raise_for_status()
                with part.open('wb')as out:
                    for block in resp.iter_content(2**20):
                        out.write(block)
                        if out.tell()>d['size']:raise ValueError('too many bytes')
            if part.stat().st_size!=d['size'] or sha(part)!=expected:raise ValueError('bad transfer '+file.name)
            part.replace(file);return
        except requests.RequestException:
            if attempt==3:raise
            time.sleep(3+attempt)
def array(c,j):
    start,end=map(int,c.offsets.slice(j,2).to_pylist())
    a,b=c.values.offsets[start].as_py(),c.values.offsets[end].as_py()
    return c.values.values.slice(a,b-a).to_numpy().reshape(end-start,-1)
def select():
    if not __debug__:raise ValueError('do not turn off assertions')
    meta=read(HERE/'atlas.json')
    assert meta['corpus']=='Qualzz20/ATLAS-15k'and meta['rev']=='fabd0c5496d5584a5f4c5783ee60d471198e182f'
    assert sha(HERE/'locations.csv')==meta['locations_sha256']
    assert sha(HERE/'ct-index.json')==meta['ct_sha256']
    src=read(HERE/'ct-index.json')['sources']
    assert set(src)==FIT|VALID and not FIT&VALID and not set(src)&RESERVED
    sources={k:{'scan':a['scan'],'zarr':{'shape':a['shape']}}for k,a in src.items()}
    ids={};hashes={}
    with (HERE/'locations.csv').open(encoding='utf8',newline='')as f:
        for pos,r in enumerate(csv.DictReader(f)):
            part=r['split'];k=r['id'];t=r['scroll'][5:]
            assert k not in ids and int(r['order'])==pos and t in {'fit':FIT,'validation':VALID}[part]
            ctr=[int(r[c])for c in 'xyz']
            assert all(int(r[c+'_start'])==v-56 and int(r[c+'_stop'])==v+56 for c,v in zip('xyz',ctr))
            assert k==r['scroll']+'-x%05d-y%05d-z%05d'%tuple(ctr)
            assert r['used'] in ('yes','no')
            ids[k]=dict(id=k,scroll=r['scroll'],centre_xyz=ctr,scan=sources[t]['scan'],file=int(r['shard']),split=part,
                        used=r['used']=='yes',**{'3DINK_PRIZE_ALLOWED':True})
            hashes[k]=r['grid_sha256']
    assert len(ids)==5246
    for part,n in [('fit',5053),('validation',192)]:
        assert sum(r['used']and r['split']==part for r in ids.values())==n
    return meta,sources,ids,hashes

def prepare(directory,offline=False,work=HERE):
    pa.set_cpu_count(1)
    meta,sources,rows,hashes=select()
    directory.mkdir(exist_ok=True,parents=True)
    grid=work/'grids';grid.mkdir(exist_ok=True,parents=True)
    for i,d in enumerate(meta['files']):
        need={k for k,r in rows.items()if r['file']==i}
        if not need:continue
        shard=directory/Path(d['path']).name
        if offline and not shard.is_file():raise FileNotFoundError(shard)
        download(shard,d,meta)
        print('verified shard',i,'locations',len(need),flush=True)
        columns=['id','scroll','scan','centre_xyz','3DINK_PRIZE_ALLOWED','x','y','z']
        for b in pq.ParquetFile(shard).iter_batches(batch_size=16,use_threads=False,columns=columns):
            for j,k in enumerate(b.column('id').to_pylist()):
                if k not in need:continue
                for field in ('scroll','scan','centre_xyz','3DINK_PRIZE_ALLOWED'):
                    assert b.column(field)[j].as_py()==rows[k][field],(field,k)
                g=np.stack([array(b.column(ch),j)for ch in 'zyx'],-1)
                y,x=(n//2 for n in g.shape[:2])
                patch=np.ascontiguousarray(g[y-40:y+41,x-40:x+41],np.float32)
                assert patch.shape==(81,81,3)
                out=grid/(k+'.npy')
                np.save(out,patch,allow_pickle=False)
                assert sha(out)==hashes[k],k
                need.remove(k)
        assert not need,sorted(need)[:2]
    for split in ('fit','validation'):
        selected=[r for r in rows.values()if r['split']==split]
        a=assemble(selected,grid,hashes,sources,work/split)
        assert a['rejected']==[r['id']for r in selected if not r['used']]
        assert [r['id']for r in a['atlas_rows']]==[r['id']for r in selected if r['used']]
        print(split,'geometry SHA-256',a['digest'],'matches reference',a['digest']==meta['geometry'][split],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--atlas',type=Path,default=HERE/'atlas',help='cache for the 18 ATLAS Parquet files')
    ap.add_argument('--offline',action='store_true',help='require existing Parquet files')
    ap.add_argument('--check-only',action='store_true',help='check locations and source eligibility without downloading')
    arg=ap.parse_args()
    if arg.check_only:
        select();print('5053 fitting sites, 192 validation sites, 1 rejected candidate')
    else:prepare(arg.atlas,arg.offline)
