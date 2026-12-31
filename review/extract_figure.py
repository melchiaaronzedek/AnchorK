import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import sys
# Figure 4 is unchanged in cr_v14. Its intermediate phase data live with cr_v12.
OUT = Path(sys.argv[1]) / "pdp27/cr_v12/figures"
RES = Path(sys.argv[1]) / "results"
P1G = RES / "anchork_v2/r4/stale/phase1g_304608"
PROF = RES / "anchork_v2/r4/stale/prof_304609"


def one_gpu_row(lab, cell, prof):
    call = min(json.load(open(P1G / cell / r / "v2ref.json"))["timed_median_ms"] for r in ("r1", "r2"))
    fp = min(json.load(open(P1G / cell / r / "canon.json"))["timed_median_ms"] for r in ("r1", "r2"))
    scan = None
    if prof:
        tk = json.load(open(PROF / prof))["cells"][0]["torch_profiler"]["top_kernels"]
        scan = sum(k["ms_per_call"] for k in tk if k["name"] in ("_fa_blockmax_tma", "_fa_blockmax_xs"))
    tl = call - fp
    tl = tl if tl >= 0.05 * call else None      # no tile-list part when the call is its first pass
    if tl is None:
        fp = call
    return (lab, f"{call:.1f} ms" if call >= 10 else f"{call:.2f} ms", call, fp, scan, tl, None, None, None)


ROWS_1GPU = [
    one_gpu_row("Deep 10M, 10", "deep_ip_n10000000_q512_k10", "deep_k10_q5632_default.json"),
    one_gpu_row("DataComp, 10", "datacomp_ip_n12800000_q512_k10", "datacomp_k10_q5632_default.json"),
    one_gpu_row("BIGANN 10M, 10", "bigann_l2_n10000000_q512_k10", None),
]
PH2 = json.load(open(OUT / "phases_2node.json"))
TIED = {}


def two_node_row(cell, name, k):
    c = [c for c in PH2["cells"] if c["cell"] == cell and c["k"] == k][0]
    m = c["parts_s"]
    lab = f"{name}, {k}"
    tied = int(np.median(c["tie_path_rows"]))           # tied rows as the paper defines them (two of the K+1 largest keys equal) = rows on the tie path = rows exchanged
    TIED[lab] = f"{tied:,}"
    print("two-node", lab, "jobs", c["jobs"], "call", round(c["call_s"], 3), "tied", tied)
    return (lab, f"{c['call_s']:.2f} s", c["call_s"], m["FP"], None, m["TL"], m["EX"], m["MG"], m["GO"])


ROWS_2NODE = [
    two_node_row("deep_2x4", "Deep1B", 100),
    two_node_row("deep_2x4", "Deep1B", 1000),
    two_node_row("bigann_2x4", "BIGANN 1B", 100),
    two_node_row("bigann_2x4", "BIGANN 1B", 1000),
]

# ---------------------------------------------------------------- (b) data: scaling series, job per G
SC = RES / "anchork_v2/r4/stale/scaling"
FOLDERS = {1: ["deep_G1_j305832"], 2: ["deep_G2_j305843"], 4: ["deep_G4_j305844"],
           8: ["deep_G8_j305853"]}   # engine_r9 (086f766fb0d148d7), one job per G
KS = (10, 100, 1000)
T = {"AnchorK": {}, "FAISS": {}}
for G, ds in FOLDERS.items():
    acc = {"AnchorK": {}, "FAISS": {}}
    for d in ds:
        v = json.load(open(SC / d / "strong_rep_v2.json"))
        f = json.load(open(SC / d / "strong_rep_faiss_rep.json"))
        assert v["G"] == G and all(c["nq"] == 100000 for c in v["cells"] + f["cells"])
        assert all(c["rows_differing"] == 0 for c in v["cells"]), d
        for c in v["cells"]:
            acc["AnchorK"].setdefault(c["k"], []).append(c["time"]["median_s"])
        for c in f["cells"]:
            acc["FAISS"].setdefault(c["k"], []).append(c["time"]["median_s"])
    for e in acc:
        for k, x in acc[e].items():
            T[e][(k, G)] = float(np.median(x))
Path("reference/figure.json").write_text(json.dumps([ROWS_1GPU,ROWS_2NODE,TIED,[[e,k,g,t] for e in T for (k,g),t in T[e].items()]],indent=2))
