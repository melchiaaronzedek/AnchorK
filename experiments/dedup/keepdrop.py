"""Keep / drop decisions of a near-duplicate filter from saved dedup lists (one or more part directories, in query
order): row i is dropped when some neighbour j < i has similarity >= T in its top-K list. Prints the drop count, the
sha256 of the drop mask and the sha256 of the concatenated D bits and I (the same streaming hash as dedup.py).

  python keepdrop.py 0.9 LIST_DIR [LIST_DIR ...]
"""
import hashlib
import json
import sys

import numpy as np

T = float(sys.argv[1]); dirs = sys.argv[2:]
drop = []; hD = hashlib.sha256(); hI = hashlib.sha256(); base = 0
for d in dirs:
    D = np.load(f"{d}/D.npy", mmap_mode="r"); I = np.load(f"{d}/I.npy", mmap_mode="r")
    for b in range(0, len(D), 1 << 18):
        Db, Ib = np.asarray(D[b:b + (1 << 18)]), np.asarray(I[b:b + (1 << 18)])
        rows = np.arange(base + b, base + b + len(Db))[:, None]
        drop.append(((Db >= T) & (Ib < rows) & (Ib >= 0)).any(1))
        hD.update(np.ascontiguousarray(Db).view(np.uint32).tobytes()); hI.update(np.ascontiguousarray(Ib).tobytes())
    base += len(D)
drop = np.concatenate(drop)
print(json.dumps({"threshold": T, "rows": int(len(drop)), "dropped": int(drop.sum()), "kept": int((~drop).sum()),
                  "sha256_drop_mask": hashlib.sha256(np.packbits(drop).tobytes()).hexdigest(),
                  "sha256_D": hD.hexdigest(), "sha256_I": hI.hexdigest()}))
