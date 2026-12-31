import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
OUT = Path("build")
OUT.mkdir(exist_ok=True)
ROWS_1GPU,ROWS_2NODE,TIED,points=json.loads(Path("reference/figure.json").read_text())
T={e:{(k,g):t for engine,k,g,t in points if e==engine} for e in ("AnchorK","FAISS")}
KS=(10,100,1000)
Gs=[1,2,4,8]
LEAD = {k: T["FAISS"][(k, 8)] / T["AnchorK"][(k, 8)] for k in KS}
print("lead at G=8", {k: round(v, 2) for k, v in LEAD.items()})

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.minor.size": 1.2,
    "ytick.minor.size": 1.2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "hatch.linewidth": 0.45,
    "axes.labelpad": 1.5, "legend.fontsize": 7.5, "legend.handlelength": 1.3, "legend.handleheight": 0.7,
    "legend.handletextpad": 0.35, "legend.columnspacing": 0.8, "legend.borderaxespad": 0.2,
})
INK = "black"
FILL = {  # greyscale-safe: lightness steps plus hatching, never colour alone
    "first": dict(fc="#9a9a9a", hatch=None),
    "scan":  dict(fc="#2b2b2b", hatch=None),
    "tie":   dict(fc="#d9d9d9", hatch=None),
    "exch":  dict(fc="white", hatch="xxxxxx"),
    "merge": dict(fc="white", hatch="...."),
    "other": dict(fc="white", hatch=None),
}
NAMES = {"first": "Rest of first pass", "scan": "Fused scan", "tie": "Tile lists", "exch": "Exchange", "merge": "Merge",
         "other": "Other"}

W, H = 3.5, 2.60
fig = plt.figure(figsize=(W, H))


def ax_in(x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


# ---------------------------------------------------------------- (a) stacked bars
XL, XW = 1.05, 1.60                       # bar area left edge and width (in)
YA0, YAH = 1.50, 0.78                     # bar area bottom and height (in)
axa = ax_in(XL, YA0, XW, YAH)
pitch, gap = 1.0, 0.55
ys, labels, rows = [], [], []
y = 0.0
for grp in (ROWS_1GPU, ROWS_2NODE):
    for r in grp:
        ys.append(y); labels.append(r[0]); rows.append(r); y -= pitch
    y -= gap
BH = 0.72
printed = []
for yy, r in zip(ys, rows):
    lab, ctxt, call, fp, scan, tl, ex, mg, ot = r
    parts = [p or 0.0 for p in (fp, tl, ex, mg, ot)]
    tot = sum(parts)
    sh = [100.0 * p / tot for p in parts]
    keys = ["first", "tie", "exch", "merge", "other"]
    left = 0.0
    for key, s in zip(keys, sh):
        if s > 0:
            axa.barh(yy, s, left=left, height=BH, color=FILL[key]["fc"], hatch=FILL[key]["hatch"], ec=INK, lw=0.3)
        left += s
    if scan is not None:                     # scan drawn inside the first-pass segment, from its left end
        axa.barh(yy, 100.0 * scan / tot, left=0.0, height=BH, color=FILL["scan"]["fc"], ec=INK, lw=0.3)
    axa.text(101.5, yy, ctxt + (f" ({TIED[lab]})" if lab in TIED else ""), va="center", ha="left", fontsize=7)
    printed.append((lab, ctxt, round(tot, 4), round(100 * tot / call, 2), [round(s, 2) for s in sh],
                    None if scan is None else round(100 * scan / tot, 1)))
axa.set_xlim(0, 100); axa.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
axa.set_yticks(ys); axa.set_yticklabels(labels)
axa.tick_params(axis="y", length=0, pad=2, labelsize=7)
axa.set_xticks([0, 25, 50, 75, 100]); axa.set_xticklabels(["0", "25", "50", "75", "100%"])
axa.spines[["top", "right", "left"]].set_visible(False)
axa.xaxis.grid(True, lw=0.3, color="#bbbbbb", ls=(0, (1, 1.5))); axa.set_axisbelow(True)
axa.set_xlabel("Share of call", labelpad=1.0)
# group brackets at the far left
for grp_rows, name in ((range(0, 3), "1 GPU"), (range(3, 7), "2 nodes")):
    y_top, y_bot = ys[grp_rows[0]] + 0.42, ys[grp_rows[-1]] - 0.42
    xb = (0.12 - XL) / XW                    # axes-fraction x of the bracket line, 0.12 in from the left
    axa.plot([xb + 0.012, xb, xb, xb + 0.012], [y_top, y_top, y_bot, y_bot], color=INK, lw=0.5,
             transform=axa.get_yaxis_transform(), clip_on=False)
    axa.text(xb - 0.016, (y_top + y_bot) / 2, name, rotation=90, va="center", ha="right", fontsize=7,
             transform=axa.get_yaxis_transform())
order = ["scan", "first", "tie", "exch", "merge", "other"]
handles = [Patch(fc=FILL[k]["fc"], hatch=FILL[k]["hatch"], ec=INK, lw=0.3) for k in order]
fig.legend(handles, [NAMES[k] for k in order], loc="upper center", bbox_to_anchor=(0.5 + 0.12 / W, 1.0), ncol=3,
           frameon=False, handlelength=1.1, columnspacing=1.0, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.2)
fig.text(0.03 / W, (YA0 + YAH + 0.05) / H, "(a)", fontsize=8, weight="bold", va="bottom")

# ---------------------------------------------------------------- (b) scaling, time per call
# v27: one small panel per K (shared log y axis), so the K=10 and K=100 lines no longer overlap and each lead label
# sits between its own two lines, clear of every other line.
XB0, XBG = 0.44, 0.10                     # left edge of the first panel, gap between panels (in)
XBW = (3.46 - XB0 - 2 * XBG) / 3          # width of each panel (in)
YB0, YBH = 0.30, 0.64
LS_F, LS_I, GREY = (0, (3.5, 1.6)), (0, (0.8, 1.1)), "#777777"
MK = {10: "o", 100: "o", 1000: "o"}
MS = {10: 3.0, 100: 3.0, 1000: 3.0}
LABY = {10: 3.3, 100: 4.2, 1000: 2.5}    # y of each lead label (K=10, 100: between its own two lines at G = 4..8)
LABX1000 = 10.2                           # x of the K=1000 label: centred under its arrow
axs = []
for i, k in enumerate(KS):
    ax = ax_in(XB0 + i * (XBW + XBG), YB0, XBW, YBH)
    axs.append(ax)
    for sysname, ls, mfc, lw in (("FAISS", LS_F, "white", 0.8), ("AnchorK", "-", INK, 0.9)):
        t = [T[sysname][(k, G)] for G in Gs]
        ax.plot(Gs, [t[0] / G for G in Gs], color=GREY, lw=0.6, ls=LS_I, zorder=1)
        ax.plot(Gs, t, color=INK, lw=lw, ls=ls, marker=MK[k], ms=MS[k], mfc=mfc, mec=INK, mew=0.6, zorder=3)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlim(0.8, 13.0); ax.set_ylim(0.6, 450)
    ax.set_xticks(Gs); ax.set_xticklabels([str(G) for G in Gs])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1", "10", "100"] if i == 0 else [])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, which="major", lw=0.3, color="#bbbbbb", ls=(0, (1, 1.5))); ax.set_axisbelow(True)
    ax.text(0.05, 0.04, f"$K$={k}", transform=ax.transAxes, va="bottom", ha="left", fontsize=7)
    # eight-GPU lead: arrow from AnchorK up to FAISS just right of the G=8 points, label left of it
    lo, hi = T["AnchorK"][(k, 8)], T["FAISS"][(k, 8)]
    x = 10.4
    ax.annotate("", xy=(x, hi), xytext=(x, lo),
                arrowprops=dict(arrowstyle="<|-|>", lw=0.5, color=INK, shrinkA=0, shrinkB=0, mutation_scale=3.5))
    for yy in (lo, hi):
        ax.plot([8.6, x], [yy, yy], color=GREY, lw=0.35, ls=LS_I, zorder=1)
    # K=1000: the two lines are only 4.9x apart, less than the label's height, so the label sits under the arrow's
    # lower end, right of the AnchorK point at G=8, clear of every line (the other two sit between their lines)
    lx, lha = (x * 0.95, "right") if k < 1000 else (LABX1000, "center")
    ax.text(lx, LABY[k], f"{LEAD[k]:.1f}$\\times$", va="center", ha=lha, fontsize=7,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.1))
axs[0].set_ylabel("Call time (s)", labelpad=1.0)
fig.text((XB0 + 1.5 * XBW + XBG) / W, 0.02 / H, "H200 GPUs in one node (replicated index)", ha="center", va="bottom",
         fontsize=7)
leg = [Line2D([], [], color=INK, lw=0.9, ls="-", marker="o", ms=3.0, mfc=INK, mew=0.6, label="AnchorK"),
       Line2D([], [], color=INK, lw=0.8, ls=LS_F, marker="o", ms=3.0, mfc="white", mew=0.6, label="FAISS"),
       Line2D([], [], color=GREY, lw=0.6, ls=LS_I, label="Ideal")]
fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5 + 0.12 / W, (YB0 + YBH + 0.02) / H), ncol=3,
           frameon=False, handlelength=1.8, columnspacing=1.2, handletextpad=0.3, borderaxespad=0.0)
fig.text(0.03 / W, (YB0 + YBH + 0.05) / H, "(b)", fontsize=8, weight="bold", va="bottom")

fig.savefig(OUT / "fig_phases_scaling.pdf")
fig.savefig(OUT / "fig_phases_scaling.png", dpi=300)

# ---------------------------------------------------------------- record of every plotted value
print("(a) label | printed call | sum of parts | sum / call % | shares first, tie, exch, merge, other | scan % of sum")
for p in printed:
    print("   ", *p)
print("(b) median time per call (s); lead = FAISS / AnchorK at G=8")
for k in KS:
    print(f"    K={k}: AnchorK", [round(T['AnchorK'][(k, G)], 3) for G in Gs],
          "FAISS", [round(T['FAISS'][(k, G)], 3) for G in Gs],
          "speed-up A", [round(T['AnchorK'][(k, 1)] / T['AnchorK'][(k, G)], 2) for G in Gs],
          "F", [round(T['FAISS'][(k, 1)] / T['FAISS'][(k, G)], 2) for G in Gs], f"lead {LEAD[k]:.2f}")
