"""Cumulative job time against the number of 512-query calls (K = 10), FAISS and AnchorK, start-up included, from
the start-up grid (experiments/startup, reverse order = warm kernel cache). The lines cross at the break-even m*.
Reads $ANCHORK_RESULTS/startup/<data>_q512_k10_rev/{faiss,anchork}.json. Writes breakeven.pdf/.png."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _paths import OUT as P, RES
R = RES / "startup"
sets = [("deep", "Deep", "#0072B2"), ("datacomp", "DataComp", "#D55E00"), ("bigann", "BIGANN", "#009E73")]
OFF = {"deep": (6, -11, "left"), "datacomp": (-4, 5, "right"), "bigann": (-4, 5, "right")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
f, ax = plt.subplots(figsize=(3.45, 2.1)); f.subplots_adjust(left=0.14, right=0.82, bottom=0.2, top=0.97)
import numpy as np
m = np.arange(0, 1201)
log = []
for ds, lab, c in sets:
    d = R / f"{ds}_q512_k10_rev"
    F = json.load(open(d / "faiss.json")); A = json.load(open(d / "anchork.json"))
    SF = F["setup_s"] + F["cold_s"]; SA = A["setup_s"] + A["cold_s"]
    tF = F["timed_mean_ms"] / 1e3; tA = A["timed_mean_ms"] / 1e3
    ax.plot(m, (SF + m * tF) / 60, ls="--", color=c, lw=1.1)
    ax.plot(m, (SA + m * tA) / 60, ls="-", color=c, lw=1.4)
    ms = (SA - SF) / (tF - tA)
    ax.plot([ms], [(SF + ms * tF) / 60], "o", color=c, ms=3.5)
    ax.annotate(f"{ms:.0f}", (ms, (SF + ms * tF) / 60), xytext=OFF[ds][:2], ha=OFF[ds][2],
                textcoords="offset points", fontsize=7, color=c)
    ax.annotate(lab, (1200, (SF + 1200 * tF) / 60), xytext=(3, 0), textcoords="offset points", fontsize=7,
                color=c, va="center")
    log.append((lab, round(SF, 2), round(SA, 2), round(tF * 1e3, 2), round(tA * 1e3, 2), round(ms)))
ax.plot([], [], "k--", lw=1.1, label="FAISS"); ax.plot([], [], "k-", lw=1.4, label="AnchorK")
ax.legend(frameon=False, loc="upper left")
ax.set_xlabel("Calls of 512 queries ($K=10$)"); ax.set_ylabel("Cumulative time (min)")
ax.set_xlim(0, 1200); ax.set_ylim(0, 3.7)
ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, lw=0.5)
f.savefig(P / "breakeven.pdf"); f.savefig(P / "breakeven.png", dpi=200)
print(log)
