"""quick check of all variants on a small synthetic index (debugging aid)"""
import sys, os, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import faiss, tieemu, faulthandler
faulthandler.dump_traceback_later(40, exit=True)
from validate import VARIANTS
rng = np.random.default_rng(0)
n, d, nq = int(sys.argv[1]), int(sys.argv[2]), 512
X = rng.standard_normal((n, d), dtype=np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
X = X.astype(np.float16).astype(np.float32)          # fp16-representable -> half gathers eligible
X[n // 2: n // 2 + n // 10] = X[:n // 10]            # duplicates
Q = X[rng.integers(0, n, nq)].copy()
res = faiss.StandardGpuResources(); idx = faiss.GpuIndexFlatIP(res, d); idx.add(X)
emu = tieemu.TieEmu(torch.from_numpy(X).cuda()); Qg = torch.from_numpy(Q).cuda()
for k in [int(x) for x in sys.argv[3].split(",")]:
    Df, If = idx.search(Q, k)
    for v in sys.argv[4].split(","):
        t = time.time(); print(f"k={k} {v} ...", flush=True)
        De, Ie, st = emu.search(Qg, k, **VARIANTS[v]); torch.cuda.synchronize()
        ok = np.array_equal(De.cpu().numpy().view(np.int32), Df.view(np.int32)) and np.array_equal(Ie.cpu().numpy(), If)
        print(f"k={k} {v}: ok={ok} {time.time()-t:.2f}s fma/row {st['fma']/nq:.0f} half={st['half_gather']}", flush=True)
