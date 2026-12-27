"""MIT. Download and verify the pinned weights needed by this release.

The included field model is never downloaded. Network access is opt-in for
the public checkpoints. The detector refuses incomplete or modified files.
"""
from pathlib import Path
import argparse
import hashlib
import os
import tempfile
from filelock import FileLock
import requests

ROOT=Path(__file__).resolve().parent
DEPTH='field.npz'
DEPTH_SHA='973e97c42ce6bda40ba506f109bf909957b68cc0ff211afb288f3dd14381bd3a'
READER='argus-v3.pth'
V4='reader-v4.pth'
M7='m7.pth'
ASSETS={
    READER:(272902857,'2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3',
           'https://huggingface.co/ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth'),
    V4:(138383307,'d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb',
           'https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth'),
    M7:(820473701,'17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e',
           'https://huggingface.co/scrollprize/surface_m7_nnunet/resolve/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/fold_0/checkpoint_best.pth')
}

def digest(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def fetch_asset(folder,name):
    """Keep the destination unchanged until a complete download checks out."""
    length,pin,url=ASSETS[name]
    final=folder/name
    with FileLock(str(final)+'.lock',timeout=1800):
        if final.exists():return
        fd,temp=tempfile.mkstemp(prefix=name+'-',suffix='.part',dir=folder)
        try:
            print('Fetching',name,'from',url,flush=True)
            with os.fdopen(fd,'wb')as out,requests.get(url,timeout=(15,90),stream=True)as res:
                res.raise_for_status()
                for b in res.iter_content(2**20):
                    out.write(b)
                    if out.tell()>length:raise ValueError('unexpected size for '+name)
            if Path(temp).stat().st_size!=length or digest(temp)!=pin:
                raise ValueError('wrong download checksum for '+name)
            Path(temp).replace(final)
        finally:Path(temp).unlink(missing_ok=True)

def verified(folder,fetch=False):
    folder=Path(folder)
    if not (folder/DEPTH).is_file()or digest(folder/DEPTH)!=DEPTH_SHA:
        raise ValueError('missing or changed included depth model '+str(folder/DEPTH))
    hashes={DEPTH:DEPTH_SHA}
    for name,(length,pin,_)in ASSETS.items():
        f=folder/name
        if fetch and not f.exists():fetch_asset(folder,name)
        if not f.is_file():raise FileNotFoundError('run python runner/predictor.py --fetch to obtain '+name)
        if f.stat().st_size!=length or digest(f)!=pin:raise ValueError('wrong checkpoint '+str(f))
        hashes[name]=pin
    return hashes

def load(directory,device):
    directory=Path(directory)
    pin=verified(directory)
    import torch
    from detector import Detector
    from networks import Reader,M7 as Surface
    from context_net import restore
    ink=Reader(str(directory/READER)).eval().requires_grad_(False).to(device)
    other=Reader(str(directory/V4)).eval().requires_grad_(False).to(device)
    depth=restore(directory/DEPTH,DEPTH_SHA,dict(network='context',width=64),device)
    surface=Surface(str(directory/M7)).eval().requires_grad_(False).to(device,memory_format=torch.channels_last_3d)
    return Detector(ink,other,depth,surface,device),pin
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,default=ROOT.parent/'weights')
    parser.add_argument('--fetch',action='store_true',help='obtain the public checkpoints from Hugging Face')
    args=parser.parse_args()
    for name,pin in verified(args.weights,args.fetch).items():print(name,pin,flush=True)
