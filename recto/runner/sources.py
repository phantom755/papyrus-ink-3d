"""Read-only level-zero CT sources and physical crop checks. MIT."""
from pathlib import Path
from itertools import product
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,csv,threading,time,math
from urllib.parse import urlsplit
from xml.etree import ElementTree
import numpy as np
import requests,zarr

ROOT=Path(__file__).resolve().parent
CHUNK=128
def sparse_object(reply,url):
    """Only S3's explicit missing key for this exact chunk means Zarr fill."""
    if reply.status_code!=404 or len(reply.content)>4096:return False
    if b'<!' in reply.content:return False
    try:err=ElementTree.fromstring(reply.content)
    except (ElementTree.ParseError,ValueError,LookupError):return False
    return (err.tag=='Error' and err.findtext('Code')=='NoSuchKey'
            and err.findtext('Key')==urlsplit(url).path.lstrip('/'))
def sha256(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def catalogue(directory):
    with (directory/'scrolls.tsv').open(encoding='utf-8-sig')as f:
        book={q['scroll']:q for q in csv.DictReader(f,delimiter='\t')}
    return book
def geometry(directory,scroll,axis_file,spacing):
    if scroll:
        if axis_file or spacing is not None:raise ValueError('use --scroll alone for a listed original scan')
        name=scroll if scroll.startswith('PHerc')else 'PHerc'+scroll
        book=catalogue(directory)
        if name not in book:raise ValueError('unknown scan '+name)
        row=book[name]
        shape=tuple(int(row['size_'+d])for d in 'zyx')
        spacing=float(row['voxel_um'])
        axis_file=directory/'umbilicus'/('umb_'+name+'.json')
        if row['volume']!=json.loads(axis_file.read_text())['volume']+'/0':raise ValueError('axis/volume mismatch')
    else:
        if not axis_file or spacing is None:raise ValueError('specify a listed --scroll, or both --umbilicus and --voxel-um')
        row=None;shape=None
        axis_file=Path(axis_file)
    if not math.isfinite(spacing)or spacing<=0 or 256*spacing>2500:
        raise ValueError('256 voxels must span at most 2500 micrometres in the supplied isotropic scan')
    points=json.loads(axis_file.read_text(encoding='utf-8-sig'))['control_points']
    ctrl=np.asarray([(c['z'],c['y'],c['x'])for c in points],np.float64)
    if ctrl.ndim!=2 or ctrl.shape[1]!=3 or not len(ctrl)or not np.isfinite(ctrl).all()or not (np.diff(ctrl[:,0])>0).all():
        raise ValueError('invalid axis points, expected ascending z and finite y,x')
    return ctrl,dict(axis_sha256=sha256(axis_file),voxel_um=spacing,shape=shape,original=row)

class Local:
    """Read level zero, including valid fill chunks if allowed by the user."""
    def __init__(self,path,sparse=False):
        p=Path(path).resolve(strict=True)
        if not (p/'.zarray').is_file():p=p/'0'
        if not (p/'.zarray').is_file():raise ValueError('expected a Zarr v2 level-zero array or its parent')
        self.p=p
        self.data=zarr.open_array(str(p),mode='r')
        self.shape=self.data.shape
        self.dtype=self.data.dtype
        if len(self.shape)!=3 or self.dtype!=np.dtype('uint8'):raise TypeError('expected a 3D uint8 Zarr v2 array in zyx order')
        meta=json.loads((p/'.zarray').read_text())
        self.sep=meta.get('dimension_separator','.')
        if self.sep not in ('/','.'):raise ValueError('chunk separator')
        if sparse and meta.get('fill_value')!=0:
            raise ValueError('sparse local CT requires a defined zero fill value')
        self.sparse=sparse
        self.source=dict(kind='local',root=str(p),header=sha256(p/'.zarray'),sparse=bool(sparse))
    def __getitem__(self,sel):
        if not self.sparse:
            for k in product(*(range(s.start//m,(s.stop-1)//m+1)for s,m in zip(sel,self.data.chunks))):
                key=self.sep.join(map(str,k))
                if key not in self.data.chunk_store:raise FileNotFoundError('missing source chunk '+key+' (only use --allow-sparse for intentional blanks)')
        return self.data[sel]
    def close(self):pass

class Public:
    """Read the listed public original directly. One slab at a time. No cache, credentials or upload."""
    def __init__(self,row,workers=6):
        if not row:raise ValueError('public streaming needs a listed original')
        if not 1<=workers<=16:raise ValueError('request 1 to 16 download threads')
        src=row['volume']
        prefix='s3://vesuvius-challenge-open-data/'
        if not src.startswith(prefix+row['scroll']+'/volumes/') or not src.endswith('masked.zarr/0') or '..' in src:raise ValueError('unknown source')
        self.root='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'+src[len(prefix):]+'/'
        self.local=threading.local()
        self.pool=ThreadPoolExecutor(workers)
        header=self.read('.zarray',False)
        info=json.loads(header)
        self.shape=tuple(info['shape'])
        self.dtype=np.dtype(info['dtype'])
        if self.dtype!=np.dtype('uint8')or info['chunks']!=[CHUNK]*3 or info['order']!='C' or info['compressor'] or info['filters'] or info.get('dimension_separator')!='/':
            raise ValueError('unsupported public scan encoding')
        if info.get('zarr_format')!=2 or info.get('fill_value')!=0:
            raise ValueError('public data must declare Zarr v2 with zero fill')
        self.source=dict(kind='s3',root=src,header=hashlib.sha256(header).hexdigest(),sparse='s3-named-zero-v1')
        self.zero=bytes(CHUNK**3)
    def read(self,key,chunk=True):
        if not hasattr(self.local,'client'):self.local.client=requests.Session()
        for attempt in range(5):
            try:
                r=self.local.client.get(self.root+key,timeout=(8,40))
                if chunk and sparse_object(r,self.root+key):
                    # Zarr v2, uninitialized chunks. An access error, HTTP proxy
                    # or unavailable service must never be mistaken for a blank.
                    return self.zero
                r.raise_for_status();data=r.content
                if chunk and len(data)!=CHUNK**3:raise IOError('incorrect size for '+key)
                if hashlib.md5(data,usedforsecurity=False).hexdigest()!=r.headers.get('ETag','').strip('"'):
                    raise IOError('incorrect object checksum for '+key)
                return data
            except (requests.RequestException,OSError):
                if attempt==4:raise
                time.sleep(1.7**attempt)
    def __getitem__(self,sel):
        lo=np.array([s.start for s in sel]);hi=np.array([s.stop for s in sel])
        a=np.empty(hi-lo,dtype=np.uint8)
        def fill(k):
            b=np.array(k)*CHUNK
            lower=np.maximum(b,lo);upper=np.minimum(b+CHUNK,hi)
            def box(start):return tuple(slice(int(i),int(j))for i,j in zip(lower-start,upper-start))
            data=self.read('/'.join(map(str,k)))
            a[box(lo)]=np.frombuffer(data,'u1').reshape((CHUNK,)*3)[box(b)]
        keys=product(*(range(i,j)for i,j in zip(lo//CHUNK,(hi+CHUNK-1)//CHUNK)))
        for _ in self.pool.map(fill,keys):pass
        return a
    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
