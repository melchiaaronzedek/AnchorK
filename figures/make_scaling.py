"""Replica scaling on one node: Deep 100M, 1e5 queries per call, K = 10 / 100 / 1000, AnchorK (one worker process per
GPU) and FAISS IndexReplicas; every AnchorK timed output byte-compared with FAISS. Reads
$ANCHORK_RESULTS/scaling/deep_G<G>/strong_rep_{faiss_rep,anchork}.json (experiments/scaling). Writes scaling.pdf/.png."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _paths import OUT as P, RES
R = str(RES / "scaling")
pts = {}
for d in sorted(glob.glob(f"{R}/deep_G*")):
    if not (os.path.exists(f"{d}/strong_rep_anchork.json") and os.path.exists(f"{d}/strong_rep_faiss_rep.json")):
        continue
    G = int(os.path.basename(d).split("_G")[1])
    v = json.load(open(f"{d}/strong_rep_anchork.json")); f = json.load(open(f"{d}/strong_rep_faiss_rep.json"))
    if any(c.get("rows_differing", 1) for c in v["cells"]):
        raise SystemExit(f"non-identical output in {d}")
    pts[G] = {c["k"]: (c["time"]["median_s"], next(x["time"]["median_s"] for x in f["cells"] if x["k"] == c["k"])) for c in v["cells"]}
Gs = sorted(pts)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
f, ax = plt.subplots(figsize=(3.45, 2.2)); f.subplots_adjust(left=0.16, right=0.84, bottom=0.18, top=0.86)
cols = {10: "#0072B2", 100: "#009E73", 1000: "#D55E00"}
for k, c in cols.items():
    ax.plot(Gs, [1e5 / pts[G][k][0] for G in Gs], "-o", ms=3.2, lw=1.2, color=c)
    ax.plot(Gs, [1e5 / pts[G][k][1] for G in Gs], "--s", ms=3.2, lw=1.0, color=c, mfc="white")
    ax.annotate(f"K={k}", (Gs[-1], 1e5 / pts[Gs[-1]][k][0]), xytext=(5, {10: 6, 100: -6, 1000: 0}[k]),
                textcoords="offset points", va="center", color=c, fontsize=8)
from matplotlib.lines import Line2D
ax.legend([Line2D([], [], color="k", ls="-", marker="o", ms=3), Line2D([], [], color="k", ls="--", marker="s", ms=3, mfc="white")],
          ["AnchorK", "FAISS replicas"], frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(Gs); ax.set_xticklabels([str(G) for G in Gs])
ax.minorticks_off(); ax.set_xlabel("H200 GPUs in one node"); ax.set_ylabel("Queries per second")
ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, lw=0.5)
f.savefig(P / "scaling.pdf"); f.savefig(P / "scaling.png", dpi=220)
for G in Gs:
    print(G, {k: (round(1e5 / a), round(b / a, 2), round(pts[1][k][0] / (G * a), 2)) for k, (a, b) in pts[G].items()})
