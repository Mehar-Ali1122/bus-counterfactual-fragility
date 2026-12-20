"""Methodology figure as a numbered sequence: Step 1 classify the query, Step 2 encode, Step 3 NSGA-II search,
Step 4 select and decode valid counterfactuals, Step 5 flip cost and dispersion, Step 6 cross-fitted combination
with the baselines, Final step AUROC, Delta AUROC and the H1/H2 tests. Rows read as a snake: 1-2-3, then 4-5
(right to left), then 6-final.

Usage: python make_methodology_figure.py <per_image_csv> [out_dir]
  per_image_csv: results/internal/tables/exp5_per_image.csv of the release (used only for the signal matrix in (b)).
Canvas: 160 mm wide = the printed width in the manuscript, so all font sizes are true print sizes.
Symbols and settings follow the manuscript (Eqs. 5-7, 9, 10, 14, 16, 17) and the notebook code (CFG, nsga_search,
select_diverse, fragility, crossfit, boot_delta_ci). A text-layout check (fonts >= 6 pt, text inside its box,
no overlapping labels, nothing outside the canvas) runs before saving and stops on any failure.
"""
import os
import sys
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, PathPatch
from matplotlib.path import Path
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
CSV = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else HERE
W, H = 160.0, 151.0

_have = {f.name for f in font_manager.fontManager.ttflist}
SANS = next(f for f in ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"] if f in _have)
SERIF = next(f for f in ["Times New Roman", "Liberation Serif", "DejaVu Serif"] if f in _have)
matplotlib.rcParams.update({"font.family": SANS, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                            "mathtext.fontset": "custom", "mathtext.rm": SANS, "mathtext.it": SANS + ":italic",
                            "mathtext.bf": SANS + ":bold", "mathtext.sf": SANS, "mathtext.default": "regular",
                            "mathtext.fallback": "stix"})
FS_TAB, FS_H, FS, FS_S = 8.5, 7.0, 6.6, 6.2
MIN_PT = 6.0

CAT = {   # same block colours as Fig. 1
    "data": ("#dcdcdc", "#4d4d4d"), "head": ("#ffd86e", "#a87a00"), "vae": ("#d9c9f1", "#6a4ca8"),
    "latent": ("#8be4ef", "#0b8a9a"), "search": ("#f7b3c3", "#b8325a"), "base": ("#eeeeee", "#7a7a7a"),
    "cf": ("#a6ead8", "#00926f"), "disp": ("#f9cfe0", "#c2457a"), "eval": ("#ffffff", "#000000"),
    "model": ("#bcdcf5", "#2a6fb0"),
}
NAVY, BLUE, PANEL = "#1f3b57", "#0a5fc4", "#d6d6d6"

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
TEXTS = []          # (artist, container rect or None)


def txt(x, y, s, fs=FS, ha="center", va="center", bold=False, color="black", box=None, family=None, z=8, **kw):
    t = ax.text(x, y, s, fontsize=fs, ha=ha, va=va, fontweight="bold" if bold else "normal", color=color,
                zorder=z, linespacing=1.18, family=family or SANS, **kw)
    TEXTS.append((t, box))
    return t


def rbox(x, y, w, h, fc, ec, lw=0.7, r=0.8, ls="-", z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    return (x, y, w, h)


def blk(x, y, w, h, label, cat, fs=FS, bold=False, stack=0, ha="center"):
    fc, ec = CAT[cat]
    for k in range(stack, 0, -1):
        rbox(x + 0.7 * k, y + 0.7 * k, w, h, fc, ec, r=0.5, z=3)
    b = rbox(x, y, w, h, fc, ec, r=0.5, z=4)
    if label:
        tx = x + w / 2 if ha == "center" else x + 1.0
        txt(tx, y + h / 2, label, fs=fs, bold=bold, ha=ha, box=b)
    return b


def arr(p0, p1, color=NAVY, lw=0.7, ms=4.5, conn="arc3", z=7, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=conn, zorder=z, shrinkA=0, shrinkB=0))


def thick(points, color=BLUE, lw=2.6):
    verts = list(points); codes = [Path.MOVETO] + [Path.LINETO] * (len(points) - 1)
    ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=color, lw=lw, capstyle="round", joinstyle="round", zorder=9))
    (x0, y0), (x1, y1) = points[-2], points[-1]
    ax.add_patch(FancyArrowPatch((x0 + 0.8 * (x1 - x0), y0 + 0.8 * (y1 - y0)), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=9, color=color, lw=0, zorder=10, shrinkA=0, shrinkB=0))


def image(name, x, y, s, frame="black", lw=0.5, cmap=None):
    ax.imshow(Image.open(os.path.join(ASSETS, name)), extent=(x, x + s, y + s, y), zorder=5,
              interpolation="lanczos", cmap=cmap)
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=frame, lw=lw, zorder=6))


def stack_images(name, x, y, s, n=3, dx=1.3, cmap=None):
    for k in range(n - 1, -1, -1):
        image(name, x + dx * k, y + dx * k, s, cmap=cmap)


def tab(cx, y, label):
    w = len(label) * 1.62 + 6.0
    b = rbox(cx - w / 2, y, w, 6.0, "black", "#e01b1b", lw=1.0, r=1.0, z=8)
    txt(cx, y + 3.1, label, fs=FS_TAB, bold=True, color="#ffd400", family=SERIF, z=9, box=b)


def panel(x, y, w, h):
    return rbox(x, y, w, h, PANEL, "black", lw=1.1, r=2.0, z=1)


def step(x, y, w, h, label, title):
    """Grey step card: black tab with the step number on the top border, bold title below it."""
    b = panel(x, y, w, h)
    tw = len(label) * 1.75 + 5.0
    tb = rbox(x + 2.5, y - 3.0, tw, 6.0, "black", "#e01b1b", lw=1.0, r=1.0, z=8)
    txt(x + 2.5 + tw / 2, y + 0.1, label, fs=FS_TAB, bold=True, color="#ffd400", family=SERIF, z=9, box=tb)
    txt(x + 2.5, y + 6.2, title, fs=FS_H, bold=True, ha="left", box=b)
    return b



# ------------------------------------------------------------------ rows (snake: 1 2 3 / 5 4 / 6 final)
R1, H1_ = 7.0, 43.0
R2, H2_ = 58.0, 40.0
R3, H3_ = 106.0, 43.0

# ================================================================== Step 1: classify
p1 = step(1.5, R1, 31.0, H1_, "Step 1", "Classify the query")
image("query.png", 4.0, 15.0, 13.0)
txt(25.0, 21.5, "query\n" r"$\mathbf{x}$", fs=FS, box=p1)
arr((10.5, 28.2), (10.5, 31.4))
cb = blk(3.5, 31.6, 27.0, 5.6, r"classifier $s(\cdot)$", "model", fs=FS_S, bold=True)
txt(17.0, 40.9, r"$d = 1[s(\mathbf{x}) \geq s^{*}]$", fs=FS_S, box=p1)
txt(17.0, 45.0, r"target $t = 1 - d$", fs=FS_S, box=p1)

# ================================================================== Step 2: encode
p2 = step(36.5, R1, 25.5, H1_, "Step 2", "Encode")
ey = 25.5
for k, hh in enumerate([12.0, 10.0, 8.0, 6.0]):
    blk(38.8 + k * 3.1, ey - hh / 2, 2.3, hh, "", "vae")
arr((38.8 + 3 * 3.1 + 2.4, ey), (52.6, ey))
zb = blk(52.8, ey - 4.5, 7.6, 9.0, r"$\mathbf{z}_0$" "\n64-d", "latent", fs=FS_S)
txt(44.0, 35.4, "VAE encoder", fs=FS_S, box=p2)
txt(49.25, 41.0, r"$\mathbf{z}_0$ = latent mean" "\n" r"of $\mathbf{x}$", fs=FS_S, box=p2)
thick([(32.7, 23.0), (36.3, 23.0)])

# ================================================================== Step 3: NSGA-II search
p3 = step(66.0, R1, 92.5, H1_, "Step 3", "Search the latent space with NSGA-II")
ib = blk(68.5, 17.0, 13.0, 15.0, "init\n" r"$\mathbf{z}_0 + 0.5\,\epsilon$" "\nN = 56", "search", fs=FS_S)
thick([(60.6, ey), (68.3, ey)])
ow, oh = 14.0, 8.2
c1x = [85.0, 100.5, 116.0]
top_y, bot_y = 15.8, 27.8
for lab, xx in [("tournament\nselection", c1x[0]), ("uniform\ncrossover", c1x[1]), ("Gaussian\nmutation", c1x[2])]:
    blk(xx, top_y, ow, oh, lab, "search", fs=FS_S)
eb = blk(c1x[2], bot_y, ow, oh, "evaluate\n" r"$f_1, f_2, f_3$", "search", fs=FS_S)
sb = blk(c1x[1], bot_y, ow, oh, "survival\n2N → N", "search", fs=FS_S)
arr((c1x[0] + ow + 0.1, top_y + oh / 2), (c1x[1] - 0.1, top_y + oh / 2))
arr((c1x[1] + ow + 0.1, top_y + oh / 2), (c1x[2] - 0.1, top_y + oh / 2))
arr((c1x[2] + ow / 2, top_y + oh + 0.1), (c1x[2] + ow / 2, bot_y - 0.1))
arr((c1x[2] - 0.1, bot_y + oh / 2), (c1x[1] + ow + 0.1, bot_y + oh / 2))
arr((c1x[1] - 0.1, bot_y + oh / 2), (c1x[0] + ow / 2, top_y + oh + 0.1), conn="angle,angleA=180,angleB=90,rad=1.5")
txt(c1x[0] + 3.6, bot_y + oh / 2 + 0.9, "× 35\ngen.", fs=FS_S, bold=True, box=p3)
arr((ib[0] + ib[2] + 0.1, top_y + oh / 2), (c1x[0] - 0.1, top_y + oh / 2))
# the Step 1 classifier scores every candidate
kb = blk(c1x[2] - 1.5, 39.2, ow + 3.0, 5.4, r"classifier $s(\cdot)$", "model", fs=FS_S)
arr((c1x[2] + ow / 2, kb[1] - 0.1), (c1x[2] + ow / 2, bot_y + oh + 0.1))
txt(68.5, 41.9, r"$\mathbf{x}_{cf}(\mathbf{z}) = \mathrm{clip}(\mathbf{x} + D(\mathbf{z}) - D(\mathbf{z}_0))$, Eq. (5)",
    fs=FS_S, ha="left", box=p3)
# objectives
obx = rbox(133.0, 14.0, 23.5, 33.5, "#ffffff", "black", lw=0.7, r=1.0, z=3)
txt(144.75, 16.9, "Objectives, Eq. (7)", fs=FS_S, bold=True, box=obx)
lines = [(r"$f_1 = \max(0,\, 0.5 - g)$", False), (r"validity, $g$: Eq. (6)", True),
         (r"$f_2 = \|\mathbf{x}_{cf} - \mathbf{x}\|_1 / HW$", False), (r"pixel $L_1$ change", True),
         (r"$f_3 = \bar{d}_5(\mathbf{z}, 𝒵_t) / m_t$", False), ("latent plausibility", True)]
for i, (s_, sub) in enumerate(lines):
    txt(134.2, 21.4 + i * 4.1, s_, fs=FS_S, ha="left", color="#4d4d4d" if sub else "black", box=obx)
arr((c1x[2] + ow + 0.1, bot_y + oh / 2), (132.8, bot_y + oh / 2))

# ================================================================== Step 4: select and decode (right, flows right to left)
p4 = step(84.0, R2, 74.5, H2_, "Step 4", "Select and decode valid counterfactuals")
thick([(144.75, R1 + H1_ + 0.2), (144.75, R2 - 0.2)])
txt(143.0, 54.0, "final population", fs=FS_S, color=BLUE, bold=True, ha="right")
px0, py0, pw, ph = 135.0, 67.0, 21.0, 18.0
ax.add_patch(Rectangle((px0, py0), pw, ph, fc="white", ec="black", lw=0.6, zorder=4))
rng = np.random.default_rng(3)
gx = rng.uniform(0.08, 0.55, 14); gy = 0.25 + 0.6 * (1 - gx) + rng.normal(0, 0.05, 14)
vx = np.array([0.42, 0.5, 0.6, 0.7, 0.82, 0.9]); vy = 0.18 + 0.55 * (1 - vx) + np.array([0.12, 0.05, 0.07, 0.0, 0.04, 0.02])
to = lambda u, v: (px0 + 1.5 + u * (pw - 3.0), py0 + ph - 1.5 - np.clip(v, 0, 1) * (ph - 3.0))
for u, v in zip(gx, gy):
    ax.add_patch(Circle(to(u, v), 0.55, fc="#9c9c9c", ec="white", lw=0.3, zorder=6))
for u, v in zip(vx, vy):
    ax.add_patch(Circle(to(u, v), 0.6, fc="#257de0", ec="white", lw=0.3, zorder=6))
txt(px0 + pw / 2, py0 + ph + 2.2, r"$f_2$ (schematic)", fs=FS_S, box=p4)
txt(px0 - 1.6, py0 + ph / 2, r"$f_3$", fs=FS_S, box=p4)
ax.add_patch(Circle((px0 + 0.6, 92.4), 0.6, fc="#257de0", ec="white", lw=0.3, zorder=6))
txt(px0 + 1.8, 92.4, r"valid ($g > 0$): $𝒱$", fs=FS_S, ha="left", box=p4)
ax.add_patch(Circle((px0 + 0.6, 95.5), 0.55, fc="#9c9c9c", ec="white", lw=0.3, zorder=6))
txt(px0 + 1.8, 95.5, "not valid", fs=FS_S, ha="left", box=p4)
skb = blk(112.0, 66.5, 20.0, 17.0, "K = 3 from the\nvalid first front:\nmin " r"$f_2$" ", then\nfarthest-point\nsampling", "search", fs=FS_S)
arr((px0 - 0.2, 81.0), (skb[0] + skb[2] + 0.1, 81.0))
dy = 75.0
for k, hh in enumerate([5.2, 6.8, 8.4, 10.0]):
    blk(107.9 - k * 2.7, dy - hh / 2, 2.0, hh, "", "vae")
arr((skb[0] - 0.1, dy), (110.0, dy))
txt(103.8, 67.9, r"decoder $D$", fs=FS_S, box=p4)
stack_images("nsga_cf.png", 86.0, 68.5, 10.0)
txt(93.6, 89.0, r"$\mathbf{x}_{cf,k}$, k = 1, 2, 3" "\n" "Eq. (5)", fs=FS_S, box=p4)

# ================================================================== Step 5: signals (left, right to left)
p5 = step(1.5, R2, 79.0, H2_, "Step 5", "Compute the fragility signals")
thick([(83.8, 78.0), (80.7, 78.0)])
fcb = blk(3.5, 65.5, 73.5, 11.0, "", "cf")
txt(5.0, 68.4, "Flip cost, Eq. (9)", fs=FS_S, bold=True, ha="left", box=fcb)
txt(5.0, 72.9, r"$c(\mathbf{x}) = \mathrm{min}_{\mathbf{z} \in 𝒱}\, f_2(\mathbf{z})$ ($c = 1$ if $𝒱 = \emptyset$),   $u_{FC} = -\log(c(\mathbf{x}) + 10^{-6})$",
    fs=FS_S, ha="left", box=fcb)
arr((80.2, 77.2), (77.2, 72.0))
stack_images("nsga_mask.png", 64.0, 78.4, 8.0, cmap="gray")
arr((80.2, 78.8), (74.9, 82.5))
txt(69.2, 93.6, r"$M_k$: top 10 % of" "\n" r"$|\mathbf{x}_{cf,k} - \mathbf{x}|$", fs=FS_S, box=p5)
vc = (54.5, 85.0)
ax.add_patch(Circle((vc[0] - 1.8, vc[1]), 3.5, fc="#f2a6c6", ec="#c2457a", lw=0.7, alpha=0.75, zorder=5))
ax.add_patch(Circle((vc[0] + 1.8, vc[1]), 3.5, fc="#9fd3f5", ec="#2a6fb0", lw=0.7, alpha=0.75, zorder=5))
txt(vc[0], 93.0, r"IoU$(M_k, M_{k'})$", fs=FS_S, box=p5)
arr((63.7, 83.5), (59.9, 84.6))
udb = blk(3.5, 79.0, 41.5, 16.5, "", "disp")
txt(24.25, 82.0, "Dispersion, Eq. (10)", fs=FS_S, bold=True, box=udb)
txt(24.25, 87.4, r"$u_{DISP} = 1 - \frac{2}{K(K-1)}\sum_{k<k'} \mathrm{IoU}(M_k, M_{k'})$", fs=FS_S, box=udb)
txt(24.25, 92.6, "0 if fewer than two valid CFs", fs=FS_S, box=udb)
arr((48.6, 85.0), (45.2, 85.0))

# ================================================================== Step 6: combine with baselines
p6 = step(1.5, R3, 94.0, H3_, "Step 6", "Combine with the five baselines")
thick([(24.25, R2 + H2_ + 0.2), (24.25, R3 - 0.2)])
txt(26.3, 102.0, r"$u_{FC}, u_{DISP}$ for every test image", fs=FS_S, color=BLUE, bold=True, ha="left")
d = pd.read_csv(CSV)
s = d[(d.arch == "CNN") & (d.seed == 0) & (d.cond == "clean")].copy()
cols = [("$u_M$", -s.margin.values), ("$u_{TTA}$", s.tta_std.values), ("$u_{ENS}$", s.ens_std.values),
        ("$u_T$", -np.log(s.trust.values + 1e-12)), ("$u_{kNN}$", s.knn.values),
        ("$u_{FC}$", -np.log(s.flip_cost.values + 1e-6)), ("$u_{DISP}$", s.dispersion.values)]
M = np.column_stack([v for _, v in cols]).astype(float)
M = np.clip((M - M.mean(0)) / (M.std(0) + 1e-12), -2.5, 2.5)
e = s.err.values
order = np.argsort(-e, kind="stable")
M, e = M[order], e[order]
mx0, my0, mcw, mh = 9.5, 120.5, 2.55, 24.0
ax.imshow(M, extent=(mx0, mx0 + 7 * mcw, my0 + mh, my0), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto",
          interpolation="nearest", zorder=5)
ax.imshow(e[:, None], extent=(mx0 + 7 * mcw + 0.8, mx0 + 8 * mcw + 0.8, my0 + mh, my0), cmap="Greys", vmin=0,
          vmax=1, aspect="auto", interpolation="nearest", zorder=5)
ax.add_patch(Rectangle((mx0, my0), 7 * mcw, mh, fill=False, ec="black", lw=0.5, zorder=6))
ax.add_patch(Rectangle((mx0 + 7 * mcw + 0.8, my0), mcw, mh, fill=False, ec="black", lw=0.5, zorder=6))
for j, (lab, _) in enumerate(cols + [("$e$", None)]):
    xx = mx0 + j * mcw + mcw / 2 + (0.8 if j == 7 else 0)
    txt(xx, my0 - 0.6, lab, fs=FS_S, rotation=90, va="bottom")
ax.add_patch(Rectangle((mx0, my0 - 0.45), 5 * mcw, 0.35, fc="#7a7a7a", ec="none", zorder=6))
ax.add_patch(Rectangle((mx0 + 5 * mcw, my0 - 0.45), 2 * mcw, 0.35, fc="#00926f", ec="none", zorder=6))
txt(mx0 - 1.9, my0 + mh / 2, "154 test images", fs=FS_S, rotation=90)
nerr = int(e.sum())
ax.plot([mx0 + 8 * mcw + 1.3, mx0 + 8 * mcw + 1.8, mx0 + 8 * mcw + 1.8, mx0 + 8 * mcw + 1.3],
        [my0, my0, my0 + mh * nerr / len(e), my0 + mh * nerr / len(e)], color="black", lw=0.5, zorder=6)
txt(mx0 + 8 * mcw + 2.4, my0 + mh * nerr / len(e) / 2, f"{nerr} errors", fs=FS_S, ha="left")
txt(mx0 + 4 * mcw + 0.4, 146.9, "z-scored, clipped at ±2.5", fs=FS_S)
cx0 = 44.5
cfb = rbox(cx0, 113.0, 49.0, 34.5, "#f3f3f3", "black", lw=0.7, ls=(0, (3, 1.5)), r=1.2, z=2)
txt(cx0 + 1.4, 115.7, "Cross-fitting, R = 10 repeats", fs=FS_S, bold=True, ha="left", box=cfb)
fx, fy, fw, fh = cx0 + 2.0, 118.6, 5.6, 4.4
for rr in range(2, -1, -1):
    for k in range(5):
        held = (k == (rr + 2) % 5)
        ax.add_patch(Rectangle((fx + k * fw + rr * 0.8, fy + rr * 0.8), fw, fh, fc="#f7b3c3" if held else "#ffffff",
                               ec="black", lw=0.5, zorder=4 + (2 - rr) * 0.1))
for k in range(5):
    txt(fx + k * fw + fw / 2, fy + fh / 2, f"{k + 1}", fs=FS_S, z=9)
txt(fx + 5 * fw + 3.4, fy + 3.0, "stratified\n5 folds", fs=FS_S, ha="left", box=cfb)
txt(fx, 129.6, "each held-out fold is scored by a", fs=FS_S, ha="left", box=cfb)
txt(fx, 132.7, "model fitted on the other four", fs=FS_S, ha="left", box=cfb)
lb1 = blk(cx0 + 2.0, 134.9, 21.0, 7.0, "base\n5 baselines", "base", fs=FS_S)
lb2 = blk(cx0 + 25.5, 134.9, 21.5, 7.0, "base + CF\n" r"+ $u_{FC}$, $u_{DISP}$", "cf", fs=FS_S)
txt(cx0 + 24.5, 144.8, r"$\hat{u}_i$ = mean over $r$ of $\hat{\mathbf{w}}^{\top}_{r,k(r,i)}\,\tilde{\mathbf{v}}_i$, Eq. (16)",
    fs=FS_S, box=cfb)
thick([(mx0 + 8 * mcw + 1.6, 139.0), (cx0 - 0.2, 139.0)])

# ================================================================== Final step: evaluate and test
p7 = step(99.5, R3, 59.0, H3_, "Final step", "Evaluate and test")
ox = 101.5
a1 = blk(ox, 114.3, 24.0, 8.4, "", "eval")
txt(ox + 12.0, 116.8, r"AUROC$(\hat{u}^{base})$", fs=FS_S, box=a1)
txt(ox + 12.0, 120.4, "Eq. (14)", fs=FS_S, box=a1)
a2 = blk(ox, 124.2, 24.0, 8.4, "", "eval")
txt(ox + 12.0, 126.7, r"AUROC$(\hat{u}^{base+CF})$", fs=FS_S, box=a2)
txt(ox + 12.0, 130.3, "Eq. (14)", fs=FS_S, box=a2)
thick([(cx0 + 49.2, 118.5), (ox - 0.3, 118.5)], lw=1.8)
thick([(cx0 + 49.2, 128.4), (ox - 0.3, 128.4)], lw=1.8)
db = blk(ox, 135.0, 24.0, 12.2, "", "cf")
txt(ox + 12.0, 137.7, r"$\Delta$AUROC", fs=FS, bold=True, box=db)
txt(ox + 12.0, 143.1, "paired bootstrap\n95 % CI (1,000)", fs=FS_S, box=db)
arr((ox + 12.0, 132.7), (ox + 12.0, 134.9))
hx = 128.0
hb = rbox(hx, 111.0, 28.5, 36.0, "#ffffff", "black", lw=0.8, r=1.2, z=3)
hl = [(r"$\bf{H1}$ (per setting):", 0), ("lower 95 % bound of", 0), (r"AUROC$(u_{FC})$ > 0.5", 0),
      (r"$\bf{H2}$ (across S settings):", 1.6), (r"$\rho_{H2} = \rho_S(\mathrm{AUROC}_s(u_M),$", 1.6),
      (r"$\Delta\mathrm{AUROC}_s) < 0$, Eq. (17)", 1.6), ("BUS-BRA: folds and", 3.2), ("resamples by patient", 3.2)]
for i, (s_, off) in enumerate(hl):
    txt(hx + 1.2, 113.9 + i * 3.75 + off, s_, fs=FS_S, ha="left", box=hb)
arr((ox + 24.2, 140.6), (hx - 0.1, 140.6))

# ================================================================== layout check
def qc():
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    to_mm = lambda bb: (bb.x0 / fig.dpi * 25.4, H - bb.y1 / fig.dpi * 25.4, bb.x1 / fig.dpi * 25.4,
                        H - bb.y0 / fig.dpi * 25.4)
    problems, boxes = [], []
    for t, box in TEXTS:
        if t.get_fontsize() < MIN_PT:
            problems.append(f"font {t.get_fontsize()} pt < {MIN_PT}: {t.get_text()!r}")
        x0, y0, x1, y1 = to_mm(t.get_window_extent(r))
        if x0 < 0.3 or y0 < 0.3 or x1 > W - 0.3 or y1 > H - 0.3:
            problems.append(f"outside canvas: {t.get_text()!r}")
        if box is not None:
            bx, by, bw, bh = box
            if x0 < bx + 0.25 or x1 > bx + bw - 0.25 or y0 < by + 0.15 or y1 > by + bh - 0.15:
                problems.append(f"text not inside its box ({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) vs "
                                f"({bx:.1f},{by:.1f},{bx + bw:.1f},{by + bh:.1f}): {t.get_text()!r}")
        boxes.append(((x0, y0, x1, y1), t.get_text()))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (a0, b0, a1, b1), ta = boxes[i]; (c0, d0, c1, d1), tb = boxes[j]
            if min(a1, c1) - max(a0, c0) > 0.15 and min(b1, d1) - max(b0, d0) > 0.15:
                problems.append(f"overlap: {ta!r} / {tb!r}")
    return problems


probs = qc()
for p in probs:
    print("QC:", p)
print(f"QC: {len(TEXTS)} text items checked, {len(probs)} problems")
if probs and "--force" not in sys.argv:
    sys.exit(1)
for ext in ("pdf", "svg", "png"):
    fig.savefig(os.path.join(OUT, f"fig_methodology.{ext}"), dpi=1200 if ext == "png" else None)
print("written")
