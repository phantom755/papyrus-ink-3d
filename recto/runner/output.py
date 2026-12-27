"""MIT. Sparse global coordinates, bounded memory, recoverable writes.

Use one writer per output directory on local storage. A half-written plane is
recomputed after interruption. Completion is checked against decoded data.
"""
from pathlib import Path
from itertools import product
import json,hashlib,sqlite3
import numpy as np
import zarr
from numcodecs import Blosc
from plan import section,blocks,target_block

def fingerprint(a):
    return hashlib.blake2b(np.ascontiguousarray(a),digest_size=16).digest()
class InkVolume:
    def __init__(self,path,shape,bounds,run_id,resume=False,m=128):
        self.path=Path(path)
        self.shape=tuple(map(int,shape))
        self.bounds=section(self.shape,bounds)
        self.m=int(m)
        meta=json.loads(json.dumps(dict(schema=2,shape=self.shape,zyx=self.bounds,step=m,run=run_id),allow_nan=False,sort_keys=True))
        if self.path.exists():
            if not resume:raise FileExistsError('new directory required or use --resume')
            g=zarr.open_group(str(self.path),mode='r+')
            if g.attrs.get('papyrus')!=meta:raise ValueError('different scan, region, model or settings')
            self.array=g['0']
            if tuple(self.array.shape)!=self.shape or tuple(self.array.chunks)!=(m,m,m) or self.array.dtype!=np.dtype('u1'):
                raise ValueError('output schema mismatch')
        else:
            self.path.mkdir(parents=True,exist_ok=False)
            g=zarr.open_group(str(self.path),mode='w-')
            self.array=g.create_dataset('0',shape=self.shape,chunks=(m,m,m),dtype='u1',fill_value=0,
                      dimension_separator='/',compressor=Blosc(cname='zstd',clevel=2,shuffle=Blosc.NOSHUFFLE),write_empty_chunks=True)
            g.attrs.update(papyrus=meta,complete=False)
        self.group=g
        self.db=sqlite3.connect(self.path/'blocks.sqlite')
        self.db.execute('CREATE TABLE IF NOT EXISTS written (z INTEGER,y INTEGER,x INTEGER,checksum BLOB NOT NULL,PRIMARY KEY(z,y,x)) WITHOUT ROWID')
        self.db.commit()
        self.group.attrs['complete']=False
        self.verified=False
        if self.array.order!='C' or self.array.filters or not isinstance(self.array.compressor,Blosc):raise ValueError('chunk encoding mismatch')
    def _rec(self,k):
        return self.db.execute('SELECT checksum FROM written WHERE z=? AND y=? AND x=?',tuple(map(int,k))).fetchone()
    def _intact(self,k,record):
        if record is None:return False
        try:
            local,dst=target_block(k,self.bounds,self.m)
            f=self.path/'0'/str(k[0])/str(k[1])/str(k[2])
            if not f.is_file():return False
            q=self.array[dst]
            return fingerprint(q)==record[0]
        except (OSError,RuntimeError,ValueError,EOFError):
            return False
    def done(self,k):
        record=self._rec(k)
        if record is None:return False
        if not self._intact(k,record):
            self.db.execute('DELETE FROM written WHERE z=? AND y=? AND x=?',tuple(map(int,k)))
            return False
        return True
    def put(self,k,dst,data):
        _,expected=target_block(k,self.bounds,self.m)
        if dst!=expected or data.shape!=tuple(s.stop-s.start for s in dst) or data.dtype!=np.uint8:raise ValueError('incorrect chunk')
        # Each request owns its whole storage chunk, including its zero padding.
        # A partial zarr selection would try to decode a corrupt chunk before replacing it.
        local,_=target_block(k,self.bounds,self.m)
        block=np.zeros((self.m,)*3,dtype='u1')
        block[local]=data
        wire=self.array.compressor.encode(block)
        key='0/'+'/'.join(str(i)for i in k)
        self.array.store[key]=wire
        self.db.execute('INSERT OR REPLACE INTO written VALUES(?,?,?,?)',(*map(int,k),fingerprint(data)))
    def flush(self):self.db.commit()
    def verify(self):
        self.flush()
        count=0
        for k in product(*blocks(self.bounds,self.m)):
            if not self._intact(k,self._rec(k)):
                self.group.attrs['complete']=False
                raise IOError('missing or damaged output block '+str(k))
            count+=1
        self.group.attrs.update(complete=True,blocks=count)
        self.verified=True
        return count
    def __enter__(self):return self
    def __exit__(self,typ,val,tb):
        if typ is None:self.flush()
        else:self.db.rollback()
        self.db.close()
