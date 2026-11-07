"""AnchorK pipeline, printed at \\textwidth, 1:1. Writes pipeline.pdf/.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from _paths import OUT as P  # noqa: E402
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "pdf.fonttype": 42})
W, H = 7.1, 1.32
f = plt.figure(figsize=(W, H)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
BLUE, LBLUE, GREY, ORANGE, LOR = "#0072B2", "#E3EEF7", "#333333", "#D55E00", "#FBE9DF"


def box(x, y, w, h, title, body, fc=LBLUE, ec=BLUE, ls="-"):
    ax.add_patch(FancyBboxPatch((x + .02, y + .02), w - .04, h - .04, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec=ec, lw=0.8, ls=ls))
    ax.text(x + w / 2, y + h - 0.08, title, ha="center", va="top", fontsize=9, weight="bold")
    ax.text(x + w / 2, y + h - 0.27, body, ha="center", va="top", fontsize=8, color=GREY, linespacing=1.1)


def arrow(a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=0.8, color="black", shrinkA=0, shrinkB=0, **kw))


bw, bh, y, gap = 1.22, 0.58, 0.58, 0.2
xs = [0.04 + i * (bw + gap) for i in range(5)]
box(xs[0], y, bw, bh, "Fused scan", "fp16 tensor cores,\nkeeps block maxima")
box(xs[1], y, bw, bh, "Certified filter", "drops scores that\ncannot reach the top $K$")
box(xs[2], y, bw, bh, "Exact re-score", "survivors, in the\nreference’s fp32")
box(xs[3], y, bw, bh, "Ties in top $K{+}1$?", "without ties, the\nrow is final", fc="white", ec="black")
box(xs[4], y, bw, bh, "Reference bytes", "same scores, ids\nand tie order", fc=LOR, ec=ORANGE)
for i in range(4):
    arrow((xs[i] + bw, y + bh / 2), (xs[i + 1], y + bh / 2))
ax.text(xs[3] + bw + gap / 2, y + bh / 2 + 0.03, "no", ha="center", va="bottom", fontsize=8)
tx, tw, ty, th = xs[3] - 0.5, bw + 1.0, 0.03, 0.42
ax.add_patch(FancyBboxPatch((tx + .02, ty + .02), tw - .04, th - .04, boxstyle="round,pad=0.02,rounding_size=0.05", fc="white", ec=BLUE, lw=0.8))
ax.text(tx + tw / 2, ty + th - 0.07, "Rebuild flagged tile lists", ha="center", va="top", fontsize=9, weight="bold")
ax.text(tx + tw / 2, ty + th - 0.24, "merged in tile order, on any GPU or node", ha="center", va="top", fontsize=8, color=GREY)
arrow((xs[3] + bw / 2, y), (xs[3] + bw / 2, ty + th))
ax.text(xs[3] + bw / 2 + 0.05, (y + ty + th) / 2, "yes", fontsize=8, va="center")
ax.add_patch(FancyArrowPatch((tx + tw, ty + th / 2), (xs[4] + bw / 2, y), arrowstyle="-|>", mutation_scale=9, lw=0.8, color="black",
                             shrinkA=0, shrinkB=0, connectionstyle="angle,angleA=0,angleB=90,rad=0"))
ax.add_patch(FancyBboxPatch((xs[0] + .02, ty + .02), xs[1] + bw - xs[0] - .04, th - .04, boxstyle="round,pad=0.02,rounding_size=0.05", fc="white", ec=GREY, lw=0.8, ls="--"))
ax.text((xs[0] + xs[1] + bw) / 2, ty + th / 2, "If any check fails, the reference runs instead", ha="center", va="center", fontsize=8, color=GREY)
ax.plot([xs[0] + .02, xs[2] + bw - .02], [y + bh + 0.04] * 2, color=BLUE, lw=0.9)
for xx in (xs[0] + .02, xs[2] + bw - .02):
    ax.plot([xx, xx], [y + bh + 0.01, y + bh + 0.04], color=BLUE, lw=0.9)
ax.text((xs[0] + xs[2] + bw) / 2, y + bh + 0.05, "one CUDA graph, with selection", ha="center", va="bottom", fontsize=8, color=BLUE)
f.savefig(P / "pipeline.pdf"); f.savefig(P / "pipeline.png", dpi=220)
