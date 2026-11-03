"""Food-101 (101,000 photos), DINOv2-base embeddings, every photo searched against all others (top 100).
(a) rows whose stored neighbour list (score bits and ordered ids) differs from FAISS on one GPU.
(b, c) neighbours at the same position with exactly the same fp32 score: FAISS on one GPU and AnchorK return one
photo, the same FAISS search split over two GPUs another. Reads $ANCHORK_RESULTS/food101_selfjoin/ (experiments/food101)
and the images under $ANCHORK_DATA/food101. Writes food.pdf/.png."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from _paths import OUT as P, RES, DATA
R = str(RES / "food101_selfjoin"); IMG = str(DATA / "food101" / "food-101" / "images")
ids = [l.rstrip("\n").split("\t") for l in open(DATA / "food101" / "derived" / "ids.tsv")]
L = {m: np.load(f"{R}/{m}.npz") for m in ("faiss", "faiss2", "torch", "cuvs", "anchork")}
D0, I0 = L["faiss"]["D"], L["faiss"]["I"]
diff = {m: int((~((L[m]["D"].view(np.uint32) == D0.view(np.uint32)).all(1) & (L[m]["I"] == I0).all(1))).sum())
        for m in ("faiss2", "torch", "cuvs", "anchork")}
BLUE, GREY, RED = "#0072B2", "#9A9A9A", "#C0392B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
f = plt.figure(figsize=(7.16, 2.15))
ax = f.add_axes([0.075, 0.22, 0.19, 0.6])
labs = ["FAISS\n2 GPUs", "PyTorch", "cuVS", "AnchorK"]
vals = [diff["faiss2"], diff["torch"], diff["cuvs"], diff["anchork"]]
ax.bar(range(4), vals, 0.62, color=[GREY, GREY, GREY, BLUE])
for i, v in enumerate(vals):
    ax.text(i, v + 60, f"{v:,}", ha="center", va="bottom", fontsize=7.3, color=BLUE if i == 3 else "0.25",
            weight="bold" if i == 3 else None)
ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=6.2)
ax.set_ylabel("Rows changed (of 101,000)"); ax.set_ylim(0, 4200); ax.set_yticks([0, 1000, 2000, 3000, 4000])
ax.set_yticklabels(["0", "1k", "2k", "3k", "4k"])
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.25, lw=0.5)
f.text(0.005, 0.93, "(a) neighbour lists changed", fontsize=8)


def img(x, y, w, h, row, edge, label, lc):
    im = Image.open(f"{IMG}/{ids[row][2]}").convert("RGB")
    s = min(im.size); im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
    a = f.add_axes([x, y, w, h]); a.imshow(im.resize((300, 300))); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color(edge); sp.set_linewidth(1.6)
    f.text(x + w / 2, y - 0.03, label, ha="center", va="top", fontsize=7, color=lc)


def panel(x0, title, q, p, sub):
    ref, two = int(I0[q, p]), int(L["faiss2"]["I"][q, p])
    assert L["anchork"]["I"][q, p] == ref and L["faiss2"]["D"][q, p].view(np.uint32) == D0[q, p].view(np.uint32)
    f.text(x0, 0.93, title, fontsize=8)
    w, h = 0.1, 0.4
    img(x0, 0.36, w, h, q, "0.5", f"query: {ids[q][1].replace('_', ' ')}", "black")
    f.text(x0 + w + 0.012, 0.80, f"neighbour #{p}: equal fp32 scores", fontsize=6.8,
           color="0.3")
    img(x0 + w + 0.012, 0.36, w, h, ref, BLUE, ids[ref][1].replace("_", " "), BLUE)
    img(x0 + 2 * w + 0.024, 0.36, w, h, two, RED, ids[two][1].replace("_", " "), RED)
    f.text(x0 + w + 0.012 + w / 2, 0.22, "FAISS, 1 GPU\n= AnchorK", ha="center", va="top", fontsize=6.8, color=BLUE)
    f.text(x0 + 2 * w + 0.024 + w / 2, 0.22, "FAISS,\n2 GPUs", ha="center", va="top", fontsize=6.8, color=RED)
    f.text(x0, 0.02, sub, fontsize=6.8, color="0.3")


panel(0.30, "(b) two photos, one score", 26962, 8, "")
panel(0.655, "(c) one photo, two labels", 1107, 9, "")
f.savefig(P / "food.pdf"); f.savefig(P / "food.png", dpi=220)
print(diff)
