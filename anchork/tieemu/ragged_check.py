"""Root cause of the mismatches at N mod tile_cols small: are all differing entries in the ragged column tile, and
do FAISS's scores there differ from the FMA chain (= full-tile SGEMM bits)?"""
import os, sys, json
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bench")); sys.path.insert(0, os.path.join(HERE, ".."))
import faiss, data as _data, prov, tieemu
from twinflat import _triton as tk
name, n, nq, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
X, Q, meta = _data.load(name, n, nq); Q = np.ascontiguousarray(Q[:nq])
res = faiss.StandardGpuResources(); idx = faiss.GpuIndexFlatIP(res, X.shape[1]); idx.add(X)
Df, If = idx.search(Q, k)
Xg = torch.from_numpy(X).cuda(); Qg = torch.from_numpy(Q).cuda()
emu = tieemu.TieEmu(Xg); De, Ie, st = emu.search(Qg, k); De, Ie = De.cpu().numpy(), Ie.cpu().numpy()
tail0 = (n // emu.tile_cols) * emu.tile_cols
diff = ~((De.view(np.int32) == Df.view(np.int32)) & (Ie == If))
rows = np.nonzero(diff.any(1))[0]
# FMA-chain scores of FAISS's returned pairs
r = torch.arange(nq, device="cuda").repeat_interleave(k); c = torch.from_numpy(If).cuda().flatten()
ok = c >= 0
s = torch.zeros(nq * k, device="cuda"); s[ok] = tk.rescore_fma(Qg, Xg, r[ok], c[ok])
s = s.view(nq, k).cpu().numpy()
chain_eq = (s.view(np.int32) == Df.view(np.int32)) | (If < 0)
out = {"provenance": prov.provenance({"experiment": "tie_emulation/ragged_check"}), "dataset": meta.get("dataset"),
       "n": n, "k": k, "nq": nq, "tile_cols": emu.tile_cols, "ragged_first_col": int(tail0), "ragged_cols": int(n - tail0),
       "rows_mismatch": int(len(rows)),
       "faiss_pairs_in_ragged_tile": int((If >= tail0).sum()),
       "faiss_pairs_chain_differs_full_tiles": int((~chain_eq & (If < tail0)).sum()),
       "faiss_pairs_chain_differs_ragged_tile": int((~chain_eq & (If >= tail0)).sum()),
       "mismatch_rows_with_a_ragged_pair": int(sum(bool((If[rr] >= tail0).any() or (Ie[rr] >= tail0).any()) for rr in rows)),
       "mismatch_rows_without_ragged_pair": int(sum(not bool((If[rr] >= tail0).any() or (Ie[rr] >= tail0).any()) for rr in rows))}
print(json.dumps(out, indent=1, default=str))
prov.write("tie_emulation", f"ragged_check_{name}_{n}_k{k}", out)
