"""The fused scan, the certified cut and the tile lists (schematic, not data), printed at \\textwidth, 1:1. Writes kernels.pdf/.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from _paths import OUT as P  # noqa: E402
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "pdf.fonttype": 42})
W, H = 7.1, 1.5
f = plt.figure(figsize=(W, H)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
BLUE, LBLUE, GREY, ORANGE, LOR = "#0072B2", "#CFE2F1", "#333333", "#D55E00", "#F7D3BE"


def arrow(a, b, color="black", style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=8, lw=0.8, color=color, shrinkA=0, shrinkB=0))


def cell(x, y, w, h, fc="white", ec="#777777", lw=0.4, txt=None, fs=8):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw))
    if txt:
        ax.text(x + w / 2, y + h / 2 - 0.008, txt, ha="center", va="center", fontsize=fs)


def label(x, s):
    ax.text(x, H - 0.03, s, va="top", fontsize=9, weight="bold")


# (a) fused scan: what reaches memory
x0 = 0.04
label(x0, "(a) Fused scan")
n, cw, ch = 16, 0.09, 0.11
tx = x0 + n * cw + 0.08
ax.text(x0, 1.24, "Plain fp16 scan", fontsize=8.5, va="top")
for i in range(n):
    cell(x0 + i * cw, 0.98, cw, ch, fc=BLUE, ec="white")
ax.text(tx, 0.98 + ch / 2, "all scores\nwritten", fontsize=8, va="center", linespacing=1.0, color=GREY)
ax.text(x0, 0.82, "Fused scan", fontsize=8.5, va="top")
for i in range(n):
    cell(x0 + i * cw, 0.56, cw, ch, fc="white", ec="#AAAAAA")
for b in range(2):
    xa, xb = x0 + b * 8 * cw, x0 + (b + 1) * 8 * cw
    ax.plot([xa + .02, xa + .02, xb - .02, xb - .02], [0.545, 0.51, 0.51, 0.545], color=BLUE, lw=0.8)
    arrow(((xa + xb) / 2, 0.51), ((xa + xb) / 2, 0.36), color=BLUE)
    cell((xa + xb) / 2 - cw / 2, 0.25, cw, ch, fc=BLUE, ec="white")
ax.text(tx, 0.56 + ch / 2, "kept in\nregisters", fontsize=8, va="center", linespacing=1.0, color=GREY)
ax.text(tx, 0.25 + ch / 2, "one maximum\nper block", fontsize=8, va="center", linespacing=1.0, color=GREY)
ax.text(x0, 0.13, "128 times fewer bytes written", fontsize=8.5, va="top")

# (b) certified cut
x0 = 2.5
label(x0, "(b) Certified cut, $K=3$")
xa, xb, ya = x0 + 0.03, x0 + 2.12, 0.5
sc = lambda v: xa + (xb - xa) * v  # noqa: E731
blocks = [0.07, 0.19, 0.31, 0.46, 0.58, 0.72, 0.84, 0.95]
tau, th = 0.72, 0.40
ax.add_patch(Rectangle((sc(th), ya), sc(1) - sc(th), 0.6, fc=LOR, ec="none"))
ax.plot([xa, xb], [ya, ya], color="black", lw=0.7)
for v in blocks:
    keep = v >= th
    ax.plot([sc(v)], [ya + 0.12], marker="o", ms=5.5, mfc=(ORANGE if keep else "white"), mec=(ORANGE if keep else "#777777"), mew=0.8)
ax.plot([sc(th)] * 2, [ya - 0.03, ya + 0.6], color="black", lw=0.9)
ax.plot([sc(tau)] * 2, [ya - 0.03, ya + 0.6], color=BLUE, lw=0.9, ls="--")
ax.text(sc(th) - 0.04, ya + 0.58, r"$\theta$", ha="right", va="top", fontsize=9.5)
ax.text(sc(tau) + 0.04, ya + 0.58, r"$\tau$", ha="left", va="top", fontsize=9.5, color=BLUE)
arrow((sc(th), ya + 0.34), (sc(tau), ya + 0.34), style="<|-|>")
ax.text((sc(th) + sc(tau)) / 2, ya + 0.36, r"$2\varepsilon$", ha="center", va="bottom", fontsize=9)
ax.text((xa + sc(th)) / 2, ya + 0.3, "dropped", ha="center", va="center", fontsize=8.5, color=GREY)
ax.text((sc(tau) + sc(1)) / 2 + 0.03, ya + 0.3, "kept", ha="center", va="center", fontsize=8.5)
ax.text(xb, ya - 0.05, "block maximum", fontsize=8, va="top", ha="right", color=GREY)
ax.text(x0 + 0.03, 0.27, r"$\tau$ is the third largest maximum." "\n" "Every top-3 score and tie stays.", fontsize=8.5, va="top", linespacing=1.1)

# (c) tile lists
x0 = 4.86
label(x0, "(c) Tile lists, $K=2$")
lw, tw, gap = 0.46, 0.39, 0.03
xt0 = x0 + lw
tiles = [["9", "7"], ["6", "5"], ["7", "4"], ["5", "3"]]
rows = [(1.08, "2 GPUs", [(0, 2), (2, 4)]), (0.92, "4 GPUs", [(0, 1), (1, 2), (2, 3), (3, 4)])]
for yy, name, groups in rows:
    ax.text(x0, yy + 0.06, name, fontsize=8, va="center", color=GREY)
    for g, (a, b) in enumerate(groups):
        xa = xt0 + a * (tw + gap); xb = xt0 + b * (tw + gap) - gap
        ax.add_patch(Rectangle((xa, yy), xb - xa, 0.12, fc="#EEEEEE", ec="#777777", lw=0.4))
yl = 0.6
ax.text(x0, yl + 0.09, "lists", fontsize=8, va="center", color=GREY)
for t, lst in enumerate(tiles):
    xt = xt0 + t * (tw + gap)
    ax.text(xt + tw / 2, yl + 0.2, f"tile {t}", ha="center", va="bottom", fontsize=7.5, color=GREY)
    for j, k in enumerate(lst):
        tied = k == "7"
        cell(xt + j * tw / 2, yl, tw / 2, 0.19, fc=(LOR if tied else "white"), ec=(ORANGE if tied else "#777777"), lw=(0.9 if tied else 0.4), txt=k)
mid = xt0 + 2 * tw + 1.5 * gap
arrow((mid, yl - 0.02), (mid, 0.41))
ax.text(mid + 0.05, 0.495, "merge", fontsize=8, va="center", color=GREY)
ax.text(x0, 0.31, "output", fontsize=8, va="center", color=GREY)
for j, (k, tied) in enumerate([("9", 0), ("7", 1)]):
    cell(mid - 0.21 + j * 0.21, 0.215, 0.21, 0.19, fc=(LOR if tied else "white"), ec=(ORANGE if tied else "#777777"), lw=(0.9 if tied else 0.4), txt=k)
ax.text(x0, 0.11, "Each 7 keeps its slot, so the same one wins.", fontsize=8.5, va="top", linespacing=1.1)
for xx in (2.42, 4.78):
    ax.plot([xx, xx], [0.02, H - 0.03], color="#CCCCCC", lw=0.5)
f.savefig(P / "kernels.pdf"); f.savefig(P / "kernels.png", dpi=220)
