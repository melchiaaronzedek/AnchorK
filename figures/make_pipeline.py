"""AnchorK pipeline diagram (drawn at its printed width). Writes pipeline.pdf/.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from _paths import OUT as P
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
W, H = 7.1, 1.75
f = plt.figure(figsize=(W, H)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
BLUE, LBLUE, GREY, ORANGE, LOR = "#0072B2", "#E3EEF7", "#555555", "#D55E00", "#FBE9DF"


def box(x, y, w, h, title, body, fc=LBLUE, ec=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h - 0.1, title, ha="center", va="top", fontsize=8, weight="bold", color="black")
    ax.text(x + w / 2, y + h - 0.3, body, ha="center", va="top", fontsize=7, color=GREY, linespacing=1.2)


def arrow(x0, y0, x1, y1, txt=None, tx=0, ty=0.06):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="black"))
    if txt:
        ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, txt, ha="center", va="bottom", fontsize=7, color="black")


bw, bh, y = 1.25, 0.72, 0.78
xs = [0.08, 1.55, 3.02, 4.49]
box(xs[0], y, bw, bh, "Fused fp16 scan", "tensor-core products,\nfp32 accumulators;\nwrites block maxima only")
box(xs[1], y, bw, bh, "Certified cut", "drops a block only if\nrounding cannot lift it\nto the K-th score")
box(xs[2], y, bw, bh, "Exact re-score", "survivors in the\nreference's fp32 FMA\nchain: exact keys")
box(xs[3], y, bw, bh, "Tie at K-th key?", "score-determined rows\nare already final", fc="white", ec="black")
box(5.95, y, 1.07, bh, "Reference bytes", "score bits, ids,\ntie order", fc=LOR, ec=ORANGE)
for i in range(3):
    arrow(xs[i] + bw, y + bh / 2, xs[i + 1], y + bh / 2)
arrow(xs[3] + bw, y + bh / 2, 5.95, y + bh / 2, "no", ty=0.04)
# tie path below
box(3.15, 0.06, 2.55, 0.5, "Rebuild flagged tile lists", "reference slots per tile, merged in tile order;\nindependent of the GPU or node that scanned it", fc="white", ec=BLUE)
ax.add_patch(FancyArrowPatch((xs[3] + bw / 2, y), (xs[3] + bw / 2, 0.56), arrowstyle="-|>", mutation_scale=9, lw=0.9))
ax.text(xs[3] + bw / 2 + 0.06, (y + 0.56) / 2, "yes", fontsize=7, va="center")
ax.add_patch(FancyArrowPatch((5.70, 0.31), (6.48, y), arrowstyle="-|>", mutation_scale=9, lw=0.9,
                             connectionstyle="angle,angleA=0,angleB=90"))
# CUDA graph bracket over first three steps
ax.plot([xs[0], xs[2] + bw], [y + bh + 0.1] * 2, color=BLUE, lw=1.0)
for xx in (xs[0], xs[2] + bw):
    ax.plot([xx, xx], [y + bh + 0.06, y + bh + 0.1], color=BLUE, lw=1.0)
ax.text((xs[0] + xs[2] + bw) / 2, y + bh + 0.13, "one CUDA graph: 2 launches per call", ha="center", va="bottom",
        fontsize=7.5, color=BLUE, weight="bold")
ax.text(0.08, 0.3, "Any failed check → the reference\nat the original call shape", fontsize=7, color=GREY,
        va="center", linespacing=1.2)
f.savefig(P / "pipeline.pdf"); f.savefig(P / "pipeline.png", dpi=220)
