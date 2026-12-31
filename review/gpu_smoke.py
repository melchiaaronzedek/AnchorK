"""Run only on a reserved GPU after run/build_local.sh."""
import sys
from pathlib import Path
import torch
import numpy as np
import faiss
root=Path(__file__).resolve().parents[1]/'build/local/anchork'
sys.path[:0]=[str(root),str(root/'addon')]
import twinflat as tf
from twinflat import _pins,tdtr
from tieemu import tieemu,tieemu_l2
import v2p_calib
v2p_calib.install(tf)
if not __debug__:
    raise RuntimeError('Run without -O')
assert _pins.check()['ok'] and _pins.hooks(tf)['ok']
assert Path(tf.__file__).resolve().is_relative_to(root)
print(torch.cuda.get_device_name(),torch.__version__,faiss.__version__,flush=True)
assert tf._PROPS is not None
dev='cuda'
x=torch.arange(4*96,device=dev,dtype=torch.float32).reshape(4,96)%7
r=torch.arange(4,device=dev)
assert torch.equal(tdtr.chain(x,x,r,r,impl='cuda'),(x*x).sum(1))
for module,prefix in [(tieemu,'tie'),(tieemu_l2,'tie2')]:
    lib=module.lib()
    for k in (2,10,100,1000):
        ids=torch.arange(2*k,device=dev,dtype=torch.int64).repeat(2,1)
        rc=getattr(lib,prefix+'_increment')(ids.data_ptr(),2,2*k,k,10000,torch.cuda.current_stream().cuda_stream)
        assert rc==0
        assert torch.equal(ids[:,k:]-ids[:,:k],torch.full_like(ids[:,:k],10000+k))
torch.cuda.synchronize()
print('PASS native libraries, CUDA rescore and both index-offset kernels',flush=True)
