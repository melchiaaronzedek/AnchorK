"""Single-GPU host-to-host smoke benchmark on user-supplied float32 NPY arrays."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('queries',type=Path)
    parser.add_argument('--metric',choices=['ip','l2'],default='ip')
    parser.add_argument('--mode',choices=['faiss','compatible','canonical'],required=True)
    parser.add_argument('-k',type=int,default=10)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compare',type=Path,help='Saved FAISS output for compatible mode')
    args=parser.parse_args()
    if args.compare and args.mode!='compatible':
        parser.error('Byte comparison requires compatible mode')
    if args.output.exists():
        parser.error('Choose a new output file')
    os.environ['TWINFLAT_TIE_ORDER']='canonical' if args.mode=='canonical' else 'faiss'
    import numpy as np
    import torch
    import faiss
    path=Path(__file__).resolve().parents[1]/'anchork'
    sys.path[:0]=[str(path),str(path/'addon')]
    if args.mode=='faiss':
        api=faiss
    else:
        import twinflat as api
        import v2p_calib
        v2p_calib.install(api)
        from twinflat import _pins
        result=_pins.check()
        if not result['ok']:
            raise RuntimeError(result['bad'])
    x,q=[np.ascontiguousarray(np.load(p,allow_pickle=False)) for p in (args.base,args.queries)]
    if any(v.ndim!=2 or v.dtype!=np.float32 or not len(v) for v in (x,q)) or x.shape[1]!=q.shape[1]:
        parser.error('Expected nonempty float32 matrices with matching widths')
    if not 2<=args.k<=min(1000,len(x)):
        parser.error('Use K from 2 through min(1000,N)')
    if args.metric=='l2' and any(v.min()<0 or v.max()>255 or not np.equal(v,v.astype(np.uint8)).all() for v in (x,q)):
        parser.error('Use integer L2 data in [0,255]')
    cpu=(api.IndexFlatIP if args.metric=='ip' else api.IndexFlatL2)(x.shape[1])
    cpu.add(x)
    resources=faiss.StandardGpuResources()
    index=api.index_cpu_to_gpu(resources,0,cpu)
    times=[]
    for _ in range(15):
        torch.cuda.synchronize()
        start=time.perf_counter()
        d,i=index.search(q,args.k)
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
    with args.output.open('xb') as out:
        np.savez(out,D=d,I=i)
    print(json.dumps(dict(mode=args.mode,cold_ms=times[0],timed_ms=times[8:],median_ms=median(times[8:]))))
    if args.compare:
        with np.load(args.compare,allow_pickle=False) as ref:
            for name,v in [('D',d),('I',i)]:
                old=ref[name]
                if old.shape!=v.shape or old.dtype!=v.dtype or old.tobytes()!=v.tobytes():
                    raise ValueError('FAISS mismatch in '+name)

if __name__=='__main__':
    main()
