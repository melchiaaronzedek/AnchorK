import sys
from pathlib import Path
import torch, faiss, numpy as np
engine=Path('build/local/anchork').resolve()
sys.path.insert(0,str(engine))
from tieemu import tieemu,tieemu_l2
rng=np.random.default_rng(1729)
res=faiss.StandardGpuResources()
for metric,d in [('ip',96),('l2',128)]:
    x=rng.integers(0,8,size=(524288,d),dtype=np.uint8).astype(np.float32)
    x[262144:]=x[:262144]
    q=rng.integers(0,8,size=(16,d),dtype=np.uint8).astype(np.float32)
    q[0]=x[0]
    X=torch.tensor(x,device='cuda')
    Q=torch.tensor(q,device='cuda')
    cpu=(faiss.IndexFlatIP if metric=='ip' else faiss.IndexFlatL2)(d)
    gpu=faiss.index_cpu_to_gpu(res,0,cpu)
    gpu.add(x)
    impl=tieemu.TieEmu(X) if metric=='ip' else tieemu_l2.TieEmuL2(X,(X*X).sum(1))
    assert impl.n_tiles==2
    for k in (2,10,100):
        expected=gpu.search(q,k)
        D,I,stats=impl.search(Q,k,mode='emu')
        for v,w in zip([D,I],expected):
            got=v.cpu().numpy()
            assert got.dtype==w.dtype and got.shape==w.shape and got.tobytes()==w.tobytes(),(metric,k,np.count_nonzero(got!=w))
        print('PASS two-tile FAISS byte comparison',metric,k,len(q),flush=True)
