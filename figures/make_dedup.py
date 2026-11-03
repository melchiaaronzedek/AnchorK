"""DataComp 12.8M near-duplicate filtering, complete job time (index construction, calibration and every search call;
data loading excluded for both) on 1, 2 and 4 GPUs, FAISS and AnchorK. Multi-GPU job time = the slowest part.
Reads $ANCHORK_RESULTS/dedup/single/ and dedup/multi/G{2,4}/ (experiments/dedup). Writes dedup.pdf/.png, dedup.csv."""
import csv
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import OUT as P, RES
R = RES / "dedup"
out = []
for d in [str(R / "single")]:
    for m in ("faiss", "anchork"):
        J = json.load(open(f"{d}/{m}.json"))
        if J.get("status") == "ok":
            out.append(dict(G=1, method=m, total_s=J["total_s"], energy_J=J.get("energy_J"), src=d))
for d in [str(R / "multi")]:
    for G in (2, 4):
        for m in ("faiss", "anchork"):
            parts = [json.load(open(p)) for p in sorted(glob.glob(f"{d}/G{G}/{m}_p*of{G}.json"))]
            if len(parts) == G and all(p.get("status") == "ok" for p in parts):
                e = [p.get("energy_J") for p in parts]
                out.append(dict(G=G, method=m, total_s=max(p["total_s"] for p in parts),
                                energy_J=sum(e) if all(x is not None for x in e) else None, src=d))
with open(P / "dedup.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
Gs = sorted({r["G"] for r in out})
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
f, ax = plt.subplots(figsize=(3.45, 2.0)); f.subplots_adjust(left=0.14, right=0.97, bottom=0.2, top=0.93)
wd = 0.36
Gs = [G for G in Gs if {r["method"] for r in out if r["G"] == G} >= {"faiss", "anchork"}]
for i, G in enumerate(Gs):
    F = next(r for r in out if r["G"] == G and r["method"] == "faiss")["total_s"] / 60
    A = next(r for r in out if r["G"] == G and r["method"] == "anchork")["total_s"] / 60
    ax.bar(i - wd / 2, F, wd, color="#BBBBBB", label="FAISS" if i == 0 else None)
    ax.bar(i + wd / 2, A, wd, color="#0072B2", label="AnchorK" if i == 0 else None)
    ax.text(i + wd / 2, A, f"{F / A:.2f}$\\times$", ha="center", va="bottom", fontsize=7, color="#0072B2")
    ax.text(i - wd / 2, F, f"{F:.0f}", ha="center", va="bottom", fontsize=7, color="0.35")
ax.set_xticks(range(len(Gs))); ax.set_xticklabels([f"{G} GPU" + ("s" if G > 1 else "") for G in Gs])
ax.set_ylabel("Complete job (min)"); ax.legend(frameon=False, fontsize=7)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.2, lw=0.5)
f.savefig(P / "dedup.pdf"); f.savefig(P / "dedup.png", dpi=200)
for r in out:
    print(r)
