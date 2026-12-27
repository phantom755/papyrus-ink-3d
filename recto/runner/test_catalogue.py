"""MIT. Validate all public scan headers and the matching centreline pins.

A default run is offline. --online reads only the thirteen Zarr .zarray
objects from the public archive. It never fetches a scan block.
"""
from pathlib import Path
from sources import geometry,catalogue,Public
from plan import direction,blocks
import argparse
import numpy as np

def test(online=False):
    root=Path(__file__).resolve().parents[1]/'upstream'
    book=catalogue(root)
    expected='0125 0191 0211 0257 0268 0358 0800 0813 0826 1203 1218 1447 1545'.split()
    assert sorted(book)==['PHerc'+k for k in expected]
    for t in expected:
        axis,geo=geometry(root,t,None,None)
        name='PHerc'+t
        row=book[name]
        assert row['scroll']==name and geo['original']==row and geo['voxel_um']*256<=2500
        z,y,x=geo['shape']
        assert int(row['reserved_z_start'])==2*z//3
        assert np.min(axis[:,1:])>=0 and np.all(axis[:,1:]<np.array([y,x]))
        assert len(axis)>1 and np.max(np.diff(axis[:,0]))>0
        it=blocks(((2*z//3,z),(0,y),(0,x)),128)
        for k in (tuple(i.start-1 for i in it),tuple(i.stop-1 for i in it)):
            d=direction(axis,k,128)
            assert np.isfinite(d).all() and abs(np.linalg.norm(d)-1.)<1.e-7
        if online:
            handle=Public(row,1)
            try:assert handle.shape==geo['shape'],(name,handle.shape,geo['shape'])
            finally:handle.close()
        print(name,'ZYX',z,y,x,'points',len(axis),'edge um',round(geo['voxel_um']*256,3),'header checked'if online else 'offline',flush=True)
    for spacing in (0,-1,10,float('inf'),float('nan')):
        try:geometry(root,None,root/'umbilicus/umb_PHerc0211.json',spacing)
        except ValueError:continue
        raise AssertionError('invalid size accepted')
    print('All listed originals passed',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--online',action='store_true')
    test(parser.parse_args().online)
