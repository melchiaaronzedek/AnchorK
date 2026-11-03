"""Speed against reproducibility on one GPU (512 queries at offset 5,632, K = 10): for every collection and method,
x = speed-up over FAISS in the same job (timed medians), y = share of query rows whose output (score bits and ordered
ids) differs from the stored FAISS answer, over all 7 timed calls. Reads $ANCHORK_RESULTS/native/<cell>_q512_k10/
(experiments/one_gpu/native_grid.sh). Writes reproducibility.pdf/.png and reproducibility.csv."""
import csv
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import OUT as P, RES
R = RES / "native"
NAMES = {"deep_ip_n10000000": "Deep 10M", "deep_ip_n50000000": "Deep 50M", "deep_ip_n100000000": "Deep 100M",
         "t2i_ip_n50000000": "T2I 50M", "laion_ip_n20000000": "LAION 20M", "datacomp_ip_n12800000": "DataComp 12.8M",
         "bigann_l2_n10000000": "BIGANN 10M", "bigann_l2_n50000000": "BIGANN 50M"}
rows = []
latest = {}
for d in sorted(glob.glob(str(R / "*_q512_k10*"))):
    latest[os.path.basename(d).split("_q512")[0]] = d
for d in sorted(latest.values()):
    cell = os.path.basename(d).split("_q512")[0]
    try:
        F = json.load(open(f"{d}/faiss.json")); f = np.load(f"{d}/faiss_out.npz")
    except FileNotFoundError:
        continue
    D0, I0 = f["D"][0], f["I"][0]
    for role in ("anchork", "cuvs", "torch"):
        try:
            J = json.load(open(f"{d}/{role}.json")); z = np.load(f"{d}/{role}_out.npz")
        except FileNotFoundError:
            continue
        if J.get("status") != "ok":
            continue
        timed = slice(9, 16)
        same = [((z["D"][j].view(np.uint32) == D0.view(np.uint32)).all(1) & (z["I"][j] == I0).all(1)).mean()
                for j in range(16)[timed]]
        idset = [(np.sort(z["I"][j], 1) == np.sort(I0, 1)).all(1).mean() for j in range(16)[timed]]
        rows.append(dict(cell=NAMES.get(cell, cell), role=role, ms=J["timed_median_ms"], faiss_ms=F["timed_median_ms"],
                         speedup=F["timed_median_ms"] / J["timed_median_ms"], rows_identical=float(np.mean(same)),
                         idset_rows=float(np.mean(idset))))
with open(P / "reproducibility.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
f, ax = plt.subplots(figsize=(3.45, 2.2)); f.subplots_adjust(left=0.17, right=0.97, bottom=0.19, top=0.86)
sty = {"anchork": ("AnchorK", "#0072B2", "o", 26), "cuvs": ("cuVS fp32", "#E69F00", "s", 20),
       "torch": ("PyTorch fp32", "#CC79A7", "^", 22)}
ax.axhspan(-0.6, 0.6, color="#0072B2", alpha=0.07, lw=0)
for role, (lab, c, mk, sz) in sty.items():
    z = [r for r in rows if r["role"] == role]
    ax.scatter([r["speedup"] for r in z], [100 * (1 - r["rows_identical"]) for r in z], s=sz, color=c, marker=mk,
               label=lab, edgecolor="white", lw=0.4, zorder=3)
    for r in z:
        if r["rows_identical"] < 0.97:
            left = role == "torch"
            ax.annotate(r["cell"].split()[0], (r["speedup"], 100 * (1 - r["rows_identical"])),
                        xytext=(-5 if left else 5, 0), ha="right" if left else "left", va="center",
                        textcoords="offset points", fontsize=6.5, color=c)
ax.axvline(1, color="0.55", lw=0.6, ls=":")
ax.set_xscale("log"); ax.set_xlim(0.45, 22)
ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.5$\\times$", "1$\\times$", "2$\\times$", "5$\\times$", "10$\\times$", "20$\\times$"])
ax.minorticks_off()
ax.set_xlabel("Speed-up over FAISS (same job; 512 queries, $K$=10)")
ax.set_ylabel("Rows differing from\nthe stored answer (%)"); ax.set_ylim(-0.8, 12.5); ax.set_yticks([0, 4, 8, 12])
ax.text(20, 0.9, "every AnchorK row identical", ha="right", va="bottom", fontsize=6.8, color="#0072B2")
ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.2,
          columnspacing=0.9)
ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, lw=0.5)
f.savefig(P / "reproducibility.pdf"); f.savefig(P / "reproducibility.png", dpi=200)
for r in rows:
    print(r)
