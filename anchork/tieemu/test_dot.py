"""unit test: TieEmu's exact-score path (fp32 and fp16-copy gathers) vs twinflat's Triton FMA-chain rescore kernel"""
import ctypes, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import tieemu
from twinflat import _triton as tk
L = tieemu.lib()
L.tie_dot.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
for d in (96, 100, 128, 512):
    n = 4096
    X = torch.randn(n, d, device="cuda").half().float()
    DP = -(-d // 32) * 32
    Xh = torch.zeros(n, DP, dtype=torch.float16, device="cuda"); Xh[:, :d] = X.half()
    q = torch.randn(1, d, device="cuda")
    cols = torch.randperm(n, device="cuda")[:2000].int()
    ref = tk.rescore_fma(q, X, torch.zeros(len(cols), dtype=torch.long, device="cuda"), cols.long())
    for half in (False, True):
        if half and d % 8:
            continue
        out = torch.empty(len(cols), device="cuda")
        rc = L.tie_dot(ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(X.data_ptr()),
                       ctypes.c_void_p(Xh.data_ptr() if half else 0), DP, d, ctypes.c_void_p(cols.data_ptr()), len(cols),
                       ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        torch.cuda.synchronize()
        same = torch.equal(out.view(torch.int32), ref.view(torch.int32))
        t = (q @ X[cols.long()].T).flatten()
        print("out", out[:4].tolist(), "ref", ref[:4].tolist(), "torch", t[:4].tolist())
        print(f"d={d} half={half} rc={rc} identical={same} maxdiff={float((out-ref).abs().max()):.3g}", flush=True)
