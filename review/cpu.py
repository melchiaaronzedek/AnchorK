"""Exercise the actual r9 math routines without initializing CUDA."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from fractions import Fraction as F
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'anchork'))
from twinflat import core, canonical

if not __debug__:
    raise RuntimeError('Run without -O')
torch.set_num_threads(1)
rng=np.random.default_rng(19)
for _ in range(100):
    a,b=rng.standard_normal((2,9)).astype('float32')
    pairs=list(zip(map(F,a.tolist()),map(F,b.tolist())))
    assert F(canonical.exact_ip_int(a,b),1<<canonical.SHIFT)==sum(x*y for x,y in pairs)
    assert canonical.exact_l2_frac(a,b)==sum((x-y)**2 for x,y in pairs)
assert canonical.rn32(F(1)+F(1,2**24))==1
assert canonical.rn32(F(1)+F(3,2**24))==1+2**-22
t,q,m=torch.tensor(rng.random((3,256)),dtype=torch.float64)
lo=core.cut_down(t,m)
hi=core.l2_cut_up(t,q,m)
for x,y,z,l,h in zip(*[v.tolist() for v in (t,q,m,lo,hi)]):
    assert F(l)<=F(x)-F(z)
    assert F(h)>=max(0,F(x)+F(y))+F(z)-F(y)
for _ in range(100):
    ids=torch.tensor(rng.permutation(6))
    rows=ids//3
    scores=torch.tensor([2.,1.,1.,-0.,0.,-1.])[ids]
    assert core.assemble(rows,ids,scores,2,2)[2].tolist()==[True,True]
    for metric,expected in [('ip',[[0,1],[3,4]]),('l2',[[1,2],[5,3]])]:
        assert canonical.assemble(rows,ids,scores,2,2,metric)[1].tolist()==expected
assert not torch.cuda.is_initialized()
print('CPU passed: exact IP/L2, rounding, directed cuts, tie flags and canonical order')
