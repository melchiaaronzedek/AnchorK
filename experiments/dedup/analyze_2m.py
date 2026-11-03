"""DataComp 2M-prefix self-join: AnchorK against FAISS on one GPU. Byte identity of (D, I) and keep-first flips at
t = 0.9. Inputs: search.py outputs (../food101/search.py --data datacomp --n 2000000 --method {faiss,anchork}) in
$ANCHORK_RESULTS/datacomp_selfjoin/. Writes anchork_2m.json there.  python analyze_2m.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import paths  # noqa: E402
from common.dedup_rules import edges, rule_greedy  # noqa: E402

T = 0.9
R = paths.results("datacomp_selfjoin")
z = np.load(f"{R}/faiss.npz"); DF, IF = z["D"], z["I"]
N = len(DF)
a = np.load(f"{R}/anchork.npz"); D, I = a["D"], a["I"]
same = (D.view(np.uint32) == DF.view(np.uint32)).all(1) & (I == IF).all(1)
kF = rule_greedy(N, *edges(DF, IF, T)); kA = rule_greedy(N, *edges(D, I, T))
out = {"rows": N, "rows_DI_differ_from_faiss": int((~same).sum()), "GREEDY_kept": int(kA.sum()),
       "GREEDY_decisions_flipped_vs_faiss": int((kF != kA).sum())}
json.dump(out, open(f"{R}/anchork_2m.json", "w"), indent=1)
print(json.dumps(out))
