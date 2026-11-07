"""Where the speed comes from (Fig. 4): per-call time (512 queries at offset 4,096, K = 10, one GPU) of FAISS and of three
stages of AnchorK, one job, every timed output byte-identical to FAISS. Reads $ANCHORK_RESULTS/one_gpu/summary.json
(experiments/one_gpu/run_ladder.sh). Writes ladder.pdf/.png."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from _paths import OUT as P, RES  # noqa: E402

S = json.load(open(RES / "one_gpu" / "summary.json"))["rows"]
want = [("laion ip", "20M", "LAION 20M", "#CC79A7", "s"), ("datacomp ip", "12.8M", "DataComp 12.8M", "#009E73", "D"),
        ("bigann l2", "10M", "BIGANN 10M", "#D55E00", "^"), ("deep ip", "10M", "Deep 10M", "#0072B2", "o")]
N = {"20M": 20_000_000, "12.8M": 12_800_000, "10M": 10_000_000}
rows = {}
for r in S:
    for key, n, lab, _, _ in want:
        if f"{r['data']} {r['metric']}" == key and (r["n"], r["nq"], r["qoff"], r["k"]) == (N[n], 512, 4096, 10):
            rows[lab] = [r["faiss_ms"]] + [r[s]["ms"] for s in ("anchork_s1", "anchork_s2", "anchork")]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})
f, ax = plt.subplots(figsize=(3.45, 1.75)); f.subplots_adjust(left=0.105, right=0.67, bottom=0.22, top=0.98)
xs = [0, 1, 2, 3]
ylab = {"LAION 20M": 62, "DataComp 12.8M": 36, "BIGANN 10M": 21, "Deep 10M": 3.61}
for key, n, lab, c, m in want:
    v = rows[lab]
    ax.plot(xs, v, color=c, lw=1.3, marker=m, ms=4, mec="white", mew=0.4)
    ax.annotate(f"{lab}: {v[0] / v[3]:.1f}$\\times$", (3, v[3]), xytext=(3.14, ylab[lab]), textcoords="data", va="center", fontsize=7.5, annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.4, shrinkA=0, shrinkB=2))
ax.set_yscale("log"); ax.set_ylabel("ms per call", labelpad=1)
ax.set_xticks(xs); ax.set_xticklabels(["FAISS", "fp16 scan", "+ fused\nkernels", "+ graph,\nbatch repair"], fontsize=7.5)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3, lw=0.4)
ax.minorticks_off(); ax.set_yticks([3, 10, 30, 100, 300]); ax.set_yticklabels(["3", "10", "30", "100", "300"]); ax.set_ylim(2.6, 420); ax.set_xlim(-0.12, 3.05)
ax.tick_params(length=2, pad=2, labelsize=7.5)
f.savefig(P / "ladder.pdf"); f.savefig(P / "ladder.png", dpi=220)
for l in rows:
    print(l, rows[l], round(rows[l][0] / rows[l][3], 2))
