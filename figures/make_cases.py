"""Fig. 1 (two correct searches that disagree), drawn at its printed width.
(a) DataComp 12.8M: two different images with one fp32 score, ordered differently by FAISS and PyTorch;
(b) BIGANN-10M: the published ground truth and FAISS 1.8.0 swap two identifiers at the same squared distance.
Reads $ANCHORK_RESULTS/cases/cases.json and cases/img/<row>/thumb.png. These inputs are a hand-picked record of the
two queries (scores, ids, captions, thumbnails of the public DataComp images); they are not produced by the scripts
in experiments/ (see REPRODUCE.md). Writes cases.pdf/.png.
"""
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from _paths import OUT, RES  # noqa: E402


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": None, "savefig.pad_inches": 0.0})


OUTD = str(RES / "cases")
OUTP = str(OUT)
FS = 8.0              # body text (pt, printed size)
FSL = 8.5             # case labels / column headers
W = 516.0 / 72  # printed width: 0.78\textwidth of IEEEtran conference (516 pt)
H = 2.0
TH = 0.66             # thumbnail size (in)
P = 1.42              # thumbnail pitch (in)
X_LAB = 0.01          # label column
X_L = 1.60            # FAISS group start
X_R = 4.45            # other-library group start
DIFF = "#0072B2"      # different images with equal score
GREY = "#555555"
LS = 1.15
LH = 0.135            # line pitch at 7 pt (in)


def hx(s):
    return "0x" + s


def main():
    setup()
    C = json.load(open(f"{OUTD}/cases.json"))["cases"]
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def thumb(row, x, y, edge):
        im = Image.open(f"{OUTD}/img/{row}/thumb.png")
        w, h = im.size
        s = TH / max(w, h)
        iw, ih = w * s, h * s
        a = fig.add_axes([(x + (TH - iw) / 2) / W, (y + (TH - ih) / 2) / H, iw / W, ih / H])
        a.imshow(im, interpolation="lanczos"); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_linewidth(0.6); sp.set_color(edge)
        return ih

    def t(x, y, s, **kw):
        kw.setdefault("fontsize", FS); kw.setdefault("va", "top"); kw.setdefault("ha", "left")
        kw.setdefault("linespacing", LS)
        ax.text(x, y, s, **kw)

    def sep(y):
        ax.plot([0.01, W - 0.01], [y, y], color="#BBBBBB", lw=0.4)

    # each panel carries its own column labels (in (b) the left column is the published ground truth, not FAISS)
    ybot = H + 0.02

    # ---------- (a) ----------
    c = C["c_different_images_equal_score"]
    yrow = ybot - 0.04
    s9 = [r for r in c["ranks"]["faiss"] if r["row"] in c["tied_rows"]][0]["score_hex"]
    t(X_LAB, yrow, "(a) top-100 search", fontsize=FSL, weight="bold")
    t(X_LAB, yrow - 0.14, "query (caption):\n“" + "\n".join(textwrap.wrap(c["query_caption"], 22)) + "”\n"
      f"ranks 30, 31 of 12.8M:\ntwo different images,\nequal score {hx(s9)}")
    yi = yrow - 0.16 - TH

    def diff_group(x0, lib, label):
        t(x0, yrow, label, color=GREY)
        rs = [r for r in c["ranks"][lib] if r["row"] in c["tied_rows"]]
        for j, r in enumerate(rs):
            x = x0 + j * P
            ih = thumb(r["row"], x, yi, DIFF)
            cap = c["items"][str(r["row"])]["caption"]
            t(x, yi + (TH - ih) / 2 - 0.04, f"#{r['rank']}  id {r['row']}\n“{cap}”")
        t(x0 + TH + (P - TH) / 2, yi + TH / 2, "≈", ha="center", va="center", fontsize=12, color=DIFF,
          weight="bold")
        t(x0 + P + TH + 0.06, yi + TH - 0.01, "same score,\ndifferent\nimage", color=DIFF)
    diff_group(X_L, "faiss", "FAISS GPU fp32 (reference)")
    diff_group(X_R, "torch", "PyTorch fp32 (same fp32 score bits)")
    ybot = yi + 0.10 - 2 * LH - 0.08
    sep(ybot)

    # ---------- (b) ----------
    d = C["d_bigann_gt"]
    yrow = ybot - 0.04
    t(X_LAB, yrow, "(b) BIGANN-10M GT", fontsize=FSL, weight="bold")
    t(X_LAB, yrow - 0.14, f"query {d['query']}; integer L2\ndistances (exact in fp32);\n"
      "tied ids are different\nvectors")
    cx = [0.0, 0.40, 1.00, 1.80]
    for x0, key, label in ((X_L, "published_id", "published GT (big-ann-benchmarks)"),
                           (X_R, "faiss_id", "FAISS 1.8.0 (same distance bits)")):
        t(x0, yrow, label, color=GREY)
        y = yrow - 0.14
        for j, h in enumerate(["rank", "distance", "bits", "id"]):
            t(x0 + cx[j], y, h, weight="bold")
        for r in d["rows"]:
            y -= LH
            if r["differs"]:
                ax.add_patch(Rectangle((x0 - 0.02, y - LH + 0.005), 2.45, LH, fc="#E3EEF7", ec="none"))
            for j, v in enumerate([str(r["rank"]), str(int(r["dist"])), hx(r["dist_hex"]), str(r[key])]):
                t(x0 + cx[j], y, v, **({"color": DIFF, "weight": "bold"} if (j == 3 and r["differs"]) else {}))
    print("lowest text baseline (in):", round(y - LH, 3))
    fig.savefig(f"{OUTP}/cases.pdf")
    fig.savefig(f"{OUTP}/cases.png", dpi=200)
    print("wrote", f"{OUTP}/cases.pdf", "W =", round(W, 3), "in, H =", H, "in")


if __name__ == "__main__":
    main()
