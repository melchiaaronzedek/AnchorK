"""Where the speed comes from: per-call time (512 queries at offset 4,096, K = 10, one GPU) of FAISS and of three
stages of AnchorK, all measured in the same job with every timed output byte-identical to FAISS:
  stage 1 = fp16 tensor-core scan with cuBLAS scores (TOPK_KERNEL = "torch"), stage 2 = + fused block-maximum scan,
  stage 3 = + one CUDA graph for the first pass and batched tie repair (the default configuration).
Reads $ANCHORK_RESULTS/one_gpu/summary.json (experiments/one_gpu/run_ladder.sh). Writes ladder.pdf/.png."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from _paths import OUT as P, RES  # noqa: E402

S = json.load(open(RES / "one_gpu" / "summary.json"))["rows"]
want = [("deep", "ip", 10_000_000, "Deep\n10M"), ("laion", "ip", 20_000_000, "LAION\n20M"),
        ("datacomp", "ip", 12_800_000, "DataComp\n12.8M"), ("bigann", "l2", 10_000_000, "BIGANN\n10M")]
rows = {}
for r in S:
    for data, metric, n, lab in want:
        if (r["data"], r["metric"], r["n"], r["nq"], r["qoff"], r["k"]) == (data, metric, n, 512, 4096, 10):
            rows[lab] = [r["faiss_ms"]] + [r[s]["ms"] for s in ("anchork_s1", "anchork_s2", "anchork")]
want = [(w[0], w[2], w[3]) for w in want if w[3] in rows]
stages = ["FAISS (fp32)", "fp16 tensor-core scan", "+ fused scan, faster tie path", "+ one CUDA graph, batched repair"]
cols = ["#AAAAAA", "#9ECAE1", "#4292C6", "#08519C"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
f, ax = plt.subplots(figsize=(3.45, 2.45)); f.subplots_adjust(left=0.15, right=0.99, bottom=0.15, top=0.78)
labs = [w[2] for w in want]
wd = 0.2
for j, (st, c) in enumerate(zip(stages, cols)):
    xs = [i + (j - 1.5) * wd for i in range(len(labs))]
    vals = [rows[l][j] for l in labs]
    ax.bar(xs, vals, wd, color=c, label=st)
    if j == 3:
        for x, l in zip(xs, labs):
            ax.text(x, rows[l][3] * 1.12, f"{rows[l][0] / rows[l][3]:.1f}$\\times$", ha="center", va="bottom",
                    fontsize=7.5, color="#08519C", weight="bold")
ax.set_yscale("log"); ax.set_ylabel("ms per call")
ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=7.5)
ax.legend(frameon=False, fontsize=6.8, ncol=2, loc="lower center", bbox_to_anchor=(0.43, 1.0), handlelength=1.2,
          columnspacing=0.8)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.25, lw=0.5)
ax.minorticks_off(); ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
ax.set_ylim(1.5, 400)
f.savefig(P / "ladder.pdf"); f.savefig(P / "ladder.png", dpi=220)
for l in labs:
    print(l, rows[l], [round(rows[l][0] / v, 2) for v in rows[l]])
