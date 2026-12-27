"""MIT. Whole-volume and half-open region inference for Papyrus Ink 3D."""
from pathlib import Path
import argparse,sys,json,math
import torch
from filelock import FileLock
from plan import blocks,section
from sources import ROOT,geometry,Local,Public,sha256
from volume import stream
from output import InkVolume

def interval(v):
    a,sep,b=v.partition(':')
    if not sep or not a.isdecimal()or not b.isdecimal()or int(b)<=int(a):
        raise argparse.ArgumentTypeError('use nonempty START:STOP with STOP excluded')
    return int(a),int(b)
def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scroll',help='listed original, e.g. PHerc0211 or 0211')
    p.add_argument('--umbilicus',type=Path,help='custom JSON with control_points [{"z":0,"y":...,"x":...}, ...]')
    p.add_argument('--voxel-um',type=float,help='isotropic spacing of a custom scan')
    p.add_argument('--volume',required=True,help='local Zarr v2 group or level 0 array, or "public" to stream a listed original from S3')
    p.add_argument('--output',type=Path,help='new output directory for global Zarr v2 and integrity ledger')
    for d in 'zyx':p.add_argument('--'+d,type=interval,help='START:STOP in global voxels, default full axis')
    p.add_argument('--device',default='cuda',help='cuda, cuda:N, or cpu (slow)')
    p.add_argument('--weights',type=Path,default=ROOT.parent/'weights')
    p.add_argument('--group',type=int,default=6,help='scheduling group in 128-voxel blocks per side, default 6')
    p.add_argument('--threads',type=int,default=2,help='CPU tensor threads')
    p.add_argument('--workers',type=int,default=6,help='public CT download threads')
    p.add_argument('--log',type=int,default=50,help='report every N nonempty crops, 0 disables')
    p.add_argument('--allow-sparse',action='store_true',help='accept intentionally missing fill chunks in a LOCAL scan')
    p.add_argument('--resume',action='store_true',help='verify data and skip previously written blocks in a matching output')
    p.add_argument('--plan',action='store_true',help='show crop and storage bounds without inference or output')
    p.add_argument('--stop-file',type=Path,help='presence of this file interrupts safely, then use --resume')
    args=p.parse_args(argv)
    if not args.plan and args.output is None:p.error('specify --output for inference')
    if not 1<=args.group<=24 or args.threads<1 or args.log<0:p.error('invalid execution settings')
    if args.allow_sparse and args.volume=='public':p.error('--allow-sparse applies to local stores only. Public input verifies named S3 NoSuchKey replies.')
    return args

def describe(shape,bounds,group):
    z,y,x=map(len,blocks(bounds,128))
    u,v=math.ceil(y/group),math.ceil(x/group)
    return dict(shape_zyx=shape,bounds_zyx=bounds,output_blocks=z*y*x,output_uncompressed_bytes=z*y*x*128**3,
        distinct_crops=(z+1)*(y+1)*(x+1),scheduled_before_empty_skip=(z+1)*(y+u)*(x+v),
        streaming_input_upper_bound_bytes=(z+2)*(y+2*u)*(x+2*v)*128**3,
        overlap_buffer_upper_bound_bytes=min(y,group)*min(x,group)*2*2*128**3*4)
def run(args,factory=None):
    ctrl,geo=geometry(ROOT.parent/'upstream',args.scroll,args.umbilicus,args.voxel_um)
    src=Public(geo['original'],args.workers) if args.volume=='public' else Local(args.volume,args.allow_sparse)
    try:
        if geo['shape'] and tuple(geo['shape'])!=tuple(src.shape):raise ValueError('scan dimensions disagree with selected original')
        bounds=section(src.shape,tuple(axis or (0,size)for axis,size in zip((args.z,args.y,args.x),src.shape)))
        plan=describe(src.shape,bounds,args.group)
        print(json.dumps(plan,indent=2),flush=True)
        if args.plan:return plan
        stop=lambda:args.stop_file is not None and args.stop_file.exists()
        if stop():raise InterruptedError('stop file present')
        out=args.output.resolve()
        if isinstance(src,Local) and (src.p==out or out.is_relative_to(src.p) or src.p.is_relative_to(out)):
            raise ValueError('keep input and output in separate directories')
        torch.set_num_threads(args.threads)
        device=torch.device(args.device)
        if device.type not in ('cpu','cuda'):raise ValueError('unsupported device')
        if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable, run on a GPU host or select --device cpu')
        if factory is None:
            from predictor import load
            factory=load
        out.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(out)+'.lock',timeout=0):
            if out.exists()and not args.resume:raise FileExistsError('output exists, pass --resume to check compatibility')
            model,signature=factory(args.weights,device)
            code={k.name:sha256(k)for k in sorted(ROOT.glob('*.py')) if not k.name.startswith('test_')}
            run_id=dict(source=src.source,geometry=geo,weights=signature,backend=device.type,torch=str(torch.__version__),
                        code=code,overlap='gaussian-sigma48-step128',tile=256)
            with InkVolume(out,src.shape,bounds,run_id,args.resume)as sink:
                result=stream(src,sink,model,ctrl,bounds,args.group,128,device,args.log,stop)
                result['verified']=sink.verify()
                if result['verified']!=plan['output_blocks']:raise RuntimeError('incomplete verification')
            print(json.dumps(result,indent=2),flush=True)
            return result
    finally:src.close()
def main(argv=None):
    try:run(arguments(argv))
    except (KeyboardInterrupt,InterruptedError):
        print('Interrupted. Use the same command with --resume to continue.',file=sys.stderr)
        return 130
    return 0
if __name__=='__main__':raise SystemExit(main())
