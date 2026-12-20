"""Block-diagram overview of the study (version 2 of Fig. 1).

Run:  python make_architecture_blocks.py [--force]  ->  fig_architecture_blocks.pdf / .svg / .png (1200 dpi)
Layout units are drawing units on a 190-unit wide canvas; the figure is rendered at its print width of 160 mm
(the width used in the manuscript), so every font size below is the true printed size (minimum 6 pt).
A built-in text check (font size, text inside its box, no overlaps, nothing outside the canvas) must pass
before files are written; --force writes anyway.
Layer structure follows the notebook code (BUS_Counterfactual_Fragility_v2_rerun.ipynb):
ResNet-18 (torchvision), ViT-Tiny/16 (timm, 12 encoder blocks), ProtoNet (ResNet-18 layer1-3, two 1x1 add-on
convolutions, 2 x 10 prototypes, log-similarity, last layer), ConvVAE (4 stride-2 4x4 convolutions with 32-256
channels, 64-d latent; mirrored decoder), NSGA-II (initial population around z0, binary tournament on rank and
crowding, uniform crossover, Gaussian mutation, elitist survival). Images in assets/ are crops of released figures.
"""
import os
import sys
import logging
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
W, H = 190.0, 113.0
PRINT_W = 160.0                 # mm, print width in the manuscript
SCALE = PRINT_W / W             # mm per drawing unit
MIN_PT = 6.0
TEXTS = []                      # (artist, container (x, y, w, h) in drawing units or None)

_have = {f.name for f in font_manager.fontManager.ttflist}
SANS = next(f for f in ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"] if f in _have)
SERIF = next(f for f in ["Times New Roman", "Liberation Serif", "DejaVu Serif"] if f in _have)
matplotlib.rcParams.update({"font.family": SANS, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                            "mathtext.fontset": "custom", "mathtext.rm": SANS, "mathtext.it": SANS + ":italic",
                            "mathtext.bf": SANS + ":bold", "mathtext.default": "regular"})
FS_TAB, FS_LAB, FS, FS_S = 8.5, 8.0, 6.3, 6.0

# block categories: (fill, edge, legend text)
CAT = {
    "data":   ("#dcdcdc", "#4d4d4d", "Data step"),
    "cnn":    ("#bcdcf5", "#2a6fb0", "Convolutional stage"),
    "vit":    ("#c4ead6", "#2c8c5a", "Transformer stage"),
    "proto":  ("#fbcaa9", "#c4581c", "Prototype layer"),
    "head":   ("#ffd86e", "#a87a00", "Pooling / linear head"),
    "vae":    ("#d9c9f1", "#6a4ca8", "VAE (de)convolution"),
    "latent": ("#8be4ef", "#0b8a9a", "Latent code"),
    "search": ("#f7b3c3", "#b8325a", "NSGA-II operator"),
    "base":   ("#eeeeee", "#7a7a7a", "Baseline detector"),
    "cf":     ("#a6ead8", "#00926f", "Counterfactual signal"),
    "eval":   ("#ffffff", "#000000", "Combiner / evaluation"),
}
NAVY = "#1f3b57"       # thin flow arrows inside panels
BLUE = "#0a5fc4"       # thick flow arrows between panels
ORANGE = "#f47230"
PANEL = "#d6d6d6"

fig = plt.figure(figsize=(W * SCALE / 25.4, H * SCALE / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def txt(x, y, s, fs=FS, ha="center", va="center", bold=False, color="black", z=8, family=None, box=None, **kw):
    t = ax.text(x, y, s, fontsize=fs, ha=ha, va=va, fontweight="bold" if bold else "normal", color=color, zorder=z,
            linespacing=1.1, family=family or SANS, **kw)
    TEXTS.append((t, box))
    return t


def rbox(x, y, w, h, fc, ec, lw=0.7, r=0.8, ls="-", z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))


def blk(x, y, w, h, label, cat, fs=FS, stack=0, bold=False):
    fc, ec, _ = CAT[cat]
    for k in range(stack, 0, -1):            # shadow copies for repeated blocks
        rbox(x + 0.5 * k, y + 0.5 * k, w, h, fc, ec, r=0.5, z=3)
    rbox(x, y, w, h, fc, ec, r=0.5, z=4)
    if label:
        txt(x + w / 2, y + h / 2, label, fs=fs, bold=bold, box=(x, y, w, h))


def arr(p0, p1, color=NAVY, lw=0.7, ms=4.5, conn="arc3", z=7, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=conn, zorder=z, shrinkA=0, shrinkB=0))


def thick(points, color=BLUE, lw=3.0, head=True):
    """Thick rounded flow line through points (mm), with an arrow head at the end."""
    verts, codes = [points[0]], [Path.MOVETO]
    for p in points[1:]:
        verts.append(p); codes.append(Path.LINETO)
    ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=color, lw=lw, capstyle="round", joinstyle="round",
                           zorder=9))
    if head:
        (x0, y0), (x1, y1) = points[-2], points[-1]
        ax.add_patch(FancyArrowPatch((x0 + 0.8 * (x1 - x0), y0 + 0.8 * (y1 - y0)), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=10, color=color, lw=0, zorder=10, shrinkA=0, shrinkB=0))


def fat_arrow(x, y, length, color=ORANGE):
    """Outlined block arrow (input / output)."""
    hw, hl, sw = 3.2, 3.2, 1.5
    pts = [(x, y - sw), (x + length - hl, y - sw), (x + length - hl, y - hw), (x + length, y),
           (x + length - hl, y + hw), (x + length - hl, y + sw), (x, y + sw), (x, y - sw)]
    ax.add_patch(plt.Polygon(pts, closed=True, fc=color, ec="black", lw=1.0, zorder=9, joinstyle="miter"))


def image(name, x, y, s, frame="black", lw=0.5):
    ax.imshow(Image.open(os.path.join(ASSETS, name)), extent=(x, x + s, y + s, y), zorder=5, interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=frame, lw=lw, zorder=6))


def tab(cx, y, label, w=None):
    w = w or (len(label) * 1.75 + 5.0)
    rbox(cx - w / 2, y, w, 6.0, "black", "#e01b1b", lw=1.0, r=1.0, z=8)
    txt(cx, y + 3.1, label, fs=FS_TAB, bold=True, color="#ffd400", family=SERIF, z=9, box=(cx - w / 2, y, w, 6.0))


def panel(x, w, label):
    rbox(x, yP, w, hP, PANEL, "black", lw=1.1, r=2.0, z=1)
    tab(x + w / 2, 2.0, label)


# ------------------------------------------------------------------ layout
yP, hP = 10.0, 76.0
GAP = 2.6
xIn, sIn = 1.0, 12.0
x1, w1 = 18.6, 24.0
x2, w2 = x1 + w1 + GAP, 42.6
x3, w3 = x2 + w2 + GAP, 51.0
x4, w4 = x3 + w3 + GAP, 27.0
xOut = x4 + w4 + 5.5; wOut = W - 1.0 - xOut
yMid = 44.0

# ------------------------------------------------------------------ input
image("query.png", xIn, yMid - sIn / 2 - 3.0, sIn)
txt(xIn + sIn / 2, yMid + sIn / 2 - 0.5, "Input", fs=FS_LAB + 1, bold=True)
txt(xIn + sIn / 2, yMid + sIn / 2 + 4.2, "breast\nultrasound\n128 × 128", fs=FS_S, va="top")
fat_arrow(xIn + sIn + 0.5, yMid - 3.0, 4.5)

# ================================================================== 1  data audit
panel(x1, w1, "Data audit")
bx, bw = x1 + 0.9, w1 - 1.8
# stacked thumbnails: the dataset
for k in range(3):
    image("query.png" if k == 2 else ("cond_clean.png" if k == 1 else "nsga_cf.png"), bx + 4.6 + 1.3 * k, 12.4 + 1.3 * k, 9.0)
txt(x1 + w1 / 2, 26.9, "BreastMNIST", fs=FS_S)
steps = [("near-duplicates\n102 pairs", 31.0), ("label conflicts\n7 images removed", 42.0),
         ("marks, 2 raters\nκ = 0.983", 53.0), ("group split\n541 / 78 / 154", 64.0)]
for i, (s, yy) in enumerate(steps):
    blk(bx, yy, bw, 7.6, s, "data")
    if i:
        arr((bx + bw / 2, yy - 3.3), (bx + bw / 2, yy - 0.1))
# split bar
yb = 76.0; tot = 541 + 78 + 154; xs = bx
for n, c in [(541, "#9a9a9a"), (78, "#d0d0d0"), (154, "#5c5c5c")]:
    ax.add_patch(Rectangle((xs, yb), bw * n / tot, 2.0, fc=c, ec="white", lw=0.5, zorder=4)); xs += bw * n / tot
txt(x1 + w1 / 2, 80.6, "train / val / test", fs=FS_S)

# ================================================================== 2  classifiers
panel(x2, w2, "Classifiers")
cw, cg = 13.2, 0.8
cx = [x2 + 0.7 + i * (cw + cg) for i in range(3)]
heads = [("ResNet-18", "#257de0"), ("ViT-Tiny", "#00b894"), ("ProtoNet", "#f47230")]
for xx, (h_, c_) in zip(cx, heads):
    rbox(xx, 12.0, cw, 4.6, c_, "black", lw=0.6, r=0.6, z=4)
    txt(xx + cw / 2, 14.35, h_, fs=FS_S, bold=True, color="black", box=(xx, 12.0, cw, 4.6))
yy0, bh, gp = 19.0, 5.8, 2.0
cols = [
    [("conv 7×7\n+ pool", "cnn", 0), ("layer1", "cnn", 0), ("layer2", "cnn", 0), ("layer3", "cnn", 0),
     ("layer4", "cnn", 0), ("avg-pool", "head", 0), ("FC", "head", 0)],
    [("patch\nembed", "vit", 0), ("+ pos.\nembed", "vit", 0), ("encoder\nblock ×12", "vit", 2),
     ("pre-logits", "head", 0), ("linear", "head", 0)],
    [("layer1–3", "cnn", 0), ("add-on\n1×1 conv", "cnn", 0), ("2 × 10\nprototypes", "proto", 0),
     ("min dist.\n→ log-sim.", "proto", 0), ("last layer", "head", 0)],
]
ends = []
for xx, col in zip(cx, cols):
    y = yy0
    for j, (lab, cat, st) in enumerate(col):
        h = bh if len(col) == 7 else (7.2 if st == 0 else 10.0)
        blk(xx, y, cw - (0.0 if st == 0 else 1.0), h, lab, cat, stack=st)
        y_next = y + h + gp + (1.6 if st else 0.0)
        if j < len(col) - 1:
            arr((xx + cw / 2, y + h + (1.4 if st else 0.05)), (xx + cw / 2, y_next - 0.1))
        y = y_next
    ends.append(y - gp)
yo = max(ends) + 1.0
for xx, e in zip(cx, ends):
    arr((xx + cw / 2, e + 0.1), (xx + cw / 2, yo + 1.6))
txt(x2 + w2 / 2, yo + 4.2, "logit s(x), embedding e(x)", fs=FS_S)
txt(x2 + w2 / 2, yo + 7.6, "5 seeds each · Youden threshold", fs=FS_S)

# ================================================================== 3  counterfactual search
panel(x3, w3, "Counterfactual search")
# row 1: encoder
r1 = 20.0
image("query.png", x3 + 1.8, r1 - 5.0, 10.0)
txt(x3 + 6.8, r1 + 7.6, "query x", fs=FS_S)
ex = x3 + 14.4
arr((x3 + 12.0, r1), (ex - 0.3, r1))
for k, hh in enumerate([12.0, 10.0, 8.0, 6.0]):
    blk(ex + k * 3.6, r1 - hh / 2, 2.6, hh, "", "vae")
blk(ex + 4 * 3.6 + 0.4, r1 - 3.0, 2.0, 6.0, "", "head")
arr((ex + 4 * 3.6 + 2.6, r1), (ex + 4 * 3.6 + 5.0, r1))
zx = ex + 4 * 3.6 + 5.2
blk(zx, r1 - 4.0, 6.0, 8.0, "$z_0$\n64-d", "latent", fs=FS_S)
txt(ex + 7.5, r1 - 7.6, "VAE encoder", fs=FS_S)

# row 2: NSGA-II loop (right to left)
r2y, r2h = 32.5, 24.0
nb_x0, nb_x1 = x3 + 1.0, x3 + w3 - 1.0
rbox(nb_x0, r2y, nb_x1 - nb_x0, r2h, "#f3f3f3", "black", lw=0.7, ls=(0, (3, 1.5)), r=1.2, z=2)
txt(nb_x0 + 1.2, r2y + 2.2, "NSGA-II × 35", fs=FS, bold=True, ha="left")
ops = [("init\npop. 56", "search"), ("score\nf₁–f₃", "search"), ("select,\ncross", "search"),
       ("mutate", "search"), ("survive\n(elitist)", "search")]
og = 0.8; ow = (nb_x1 - nb_x0 - 1.0 - 4 * og) / 5
oy = r2y + 5.0
xs_ops = [nb_x1 - 0.5 - ow - i * (ow + og) for i in range(len(ops))]
for i, ((lab, cat), xx) in enumerate(zip(ops, xs_ops)):
    blk(xx, oy, ow, 6.6, lab, cat, fs=FS_S)
    if i:
        arr((xs_ops[i - 1] - 0.05, oy + 3.3), (xx + ow + 0.05, oy + 3.3))
# z0 -> init
arr((zx + 3.0, r1 + 4.1), (xs_ops[0] + ow / 2, oy - 0.1), conn="arc3,rad=-0.25")
# loop back: survive -> evaluate
arr((xs_ops[4] + ow / 2, oy + 6.7), (xs_ops[1] + ow / 2, oy + 6.7), conn="arc3,rad=0.28", lw=0.8)
txt((xs_ops[4] + xs_ops[1]) / 2 + ow / 2, oy + 13.0, "repeat", fs=FS_S, style="italic")
txt((nb_x0 + nb_x1) / 2, r2y + r2h - 1.9, r"$f_1$ validity  $f_2$ pixel $L_1$  $f_3$ latent kNN", fs=FS_S)

# row 3: decoder
r3 = 67.0
fz = x3 + 1.8
blk(fz, r3 - 4.0, 6.0, 8.0, r"$z^{*}$", "latent", fs=FS + 0.5, bold=True)
arr((xs_ops[4] + ow / 2, r2y + r2h + 0.05), (fz + 3.0, r3 - 4.1))
txt(fz + 7.0, r2y + r2h + 2.2, "first front: K = 3 diverse valid z", fs=FS_S, ha="left")
dx = fz + 8.6
arr((fz + 6.1, r3), (dx - 0.2, r3))
blk(dx, r3 - 3.0, 2.0, 6.0, "", "head")
for k, hh in enumerate([6.0, 8.0, 10.0, 12.0]):
    blk(dx + 3.2 + k * 3.6, r3 - hh / 2, 2.6, hh, "", "vae")
txt(dx + 8.5, r3 + 8.3, "VAE decoder D", fs=FS_S)
xcx = dx + 3.2 + 4 * 3.6 + 1.6
arr((dx + 3.2 + 3 * 3.6 + 2.7, r3), (xcx - 0.2, r3))
image("nsga_cf.png", xcx, r3 - 5.0, 10.0)
txt(xcx + 5.0, r3 + 7.4, r"$x_{cf}$", fs=FS)
txt(x3 + w3 / 2, r3 + 11.8, r"$x_{cf}$ = clip($x + D(z) - D(z_0)$)", fs=FS_S)

# ================================================================== 4  error detection
panel(x4, w4, "Error detection")
px = x4 + 1.0; pw = w4 - 2.0
for k, f in enumerate(["cond_lowcontrast.png", "cond_blur.png", "cond_speckle.png", "cond_clean.png"]):
    image(f, px + 4.5 + 1.5 * k, 12.0 + 1.1 * k, 10.0)
txt(x4 + w4 / 2, 27.6, "4 test conditions", fs=FS_S)
colw = (pw - 0.7) / 2
xl, xr = px, px + colw + 0.7
txt(xr + colw / 2, 31.2, "baselines", fs=FS_S, bold=True)
for i, s in enumerate(["margin", "TTA std", "ensemble", "trust", "kNN dist."]):
    blk(xr, 33.0 + i * 5.0, colw, 4.0, s, "base", fs=FS_S)
txt(xl + colw / 2, 44.7, "CF", fs=FS_S, bold=True)
blk(xl, 46.5, colw, 5.0, "flip cost", "cf", fs=FS_S)
blk(xl, 53.0, colw, 5.0, "dispersion", "cf", fs=FS_S)
yc = 62.0
blk(px, yc, pw, 6.6, "logistic regression\n(cross-fitted)", "eval", fs=FS_S)
arr((xl + colw / 2, 58.1), (xl + colw / 2, yc - 0.1))
arr((xr + colw / 2, 33.0 + 4 * 5.0 + 4.1), (xr + colw / 2, yc - 0.1))
blk(px, yc + 8.6, pw, 9.6, "AUROC, AURC\nΔAUROC\nH1, H2", "eval", fs=FS_S)
arr((px + pw / 2, yc + 6.7), (px + pw / 2, yc + 8.5))

# ------------------------------------------------------------------ thick flow arrows between panels
thick([(x1 + w1 + 0.2, 67.8), (x2 - 0.6, 67.8)])                                  # split -> training
ev_x = xs_ops[1] + ow / 2
thick([(x2 + w2 + 0.2, 30.2), (ev_x, 30.2), (ev_x, oy - 0.2)])                     # classifier -> f1 evaluation
thick([(xcx + 10.4, r3), (x4 - 1.3, r3), (x4 - 1.3, 49.0), (xl - 0.4, 49.0)])   # CFs -> signals
txt(ev_x - 1.0, 28.6, "classifier s(·)", fs=FS_S, ha="right", color=BLUE, bold=True, z=10)

# ================================================================== output
fat_arrow(x4 + w4 + 0.5, 33.0, 4.5)
so = wOut - 0.4
image("nsga_edit.png", xOut, 26.0, so, frame="#ffd400", lw=1.8)
txt(xOut + so / 2, 26.0 + so + 3.6, "Output", fs=FS_LAB + 1, bold=True)
txt(xOut + so / 2, 26.0 + so + 6.6, "CF edit,\nflip cost,\nerror score\nper image", fs=FS_S, va="top")

# ================================================================== legend (bottom left) and external test (bottom right)
lx0, ly0, lx1, ly1 = x1, 91.0, x3 + w3, H - 1.0
rbox(lx0, ly0, lx1 - lx0, ly1 - ly0, "white", "black", lw=1.0, ls=(0, (4, 2)), r=2.0, z=1)
items = list(CAT.items())
ncol = 3; cwl = (lx1 - lx0 - 4.0) / ncol
for i, (k, (fc, ec, lab)) in enumerate(items):
    r, c = divmod(i, ncol)
    xx = lx0 + 2.5 + c * cwl; yy = ly0 + 1.6 + r * 4.7
    rbox(xx, yy, 5.0, 3.4, fc, ec, lw=0.7, r=0.5, z=4)
    txt(xx + 6.5, yy + 1.7, lab, fs=FS, ha="left")
xx = lx0 + 2.5 + 2 * cwl; yy = ly0 + 1.6 + 3 * 4.7 + 1.7
thick([(xx, yy), (xx + 5.0, yy)], lw=2.2)
txt(xx + 6.5, yy, "Flow between stages", fs=FS, ha="left")

ex0, ey0, ex1, ey1 = x4, 92.5, W - 1.0, H - 1.0
rbox(ex0, ey0, ex1 - ex0, ey1 - ey0, PANEL, "black", lw=1.1, r=1.6, z=1)
tab((ex0 + ex1) / 2, 88.3, "External test")
bw2 = (ex1 - ex0 - 4.5) / 2
blk(ex0 + 1.5, ey0 + 3.0, bw2, 6.6, "BUS-BRA\n1,875 images", "data", fs=FS_S)
blk(ex0 + 3.0 + bw2, ey0 + 3.0, bw2, 6.6, "BrEaST\n256 images", "data", fs=FS_S)
txt((ex0 + ex1) / 2, ey0 + 14.6, "frozen models and thresholds,\nno retraining; same signals,\ncombiners and tests", fs=FS_S,
    box=(ex0, ey0 + 10.0, ex1 - ex0, ey1 - ey0 - 10.0))


def qc():
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    def to_units(bb):
        (a, b), (c, d) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return min(a, c), min(b, d), max(a, c), max(b, d)
    problems, boxes = [], []
    for t, box in TEXTS:
        if t.get_fontsize() < MIN_PT:
            problems.append(f"font {t.get_fontsize()} pt < {MIN_PT}: {t.get_text()!r}")
        x0, y0, x1, y1 = to_units(t.get_window_extent(r))
        if x0 < 0.3 or y0 < 0.3 or x1 > W - 0.3 or y1 > H - 0.3:
            problems.append(f"outside canvas: {t.get_text()!r}")
        if box is not None:
            bx, by, bw, bh = box
            if x0 < bx + 0.25 or x1 > bx + bw - 0.25 or y0 < by + 0.15 or y1 > by + bh - 0.15:
                problems.append(f"not inside box ({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) vs "
                                f"({bx:.1f},{by:.1f},{bx + bw:.1f},{by + bh:.1f}): {t.get_text()!r}")
        boxes.append(((x0, y0, x1, y1), t.get_text()))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (a0, b0, a1, b1), ta = boxes[i]; (c0, d0, c1, d1), tb = boxes[j]
            if min(a1, c1) - max(a0, c0) > 0.15 and min(b1, d1) - max(b0, d0) > 0.15:
                problems.append(f"overlap: {ta!r} / {tb!r}")
    return problems


probs = qc()
for p_ in probs:
    print("QC:", p_)
print(f"QC: {len(TEXTS)} text items checked, {len(probs)} problems; print size {W * SCALE:.0f} x {H * SCALE:.1f} mm")
if probs and "--force" not in sys.argv:
    sys.exit(1)
for ext in ("pdf", "svg", "png"):
    fig.savefig(os.path.join(HERE, f"fig_architecture_blocks.{ext}"), dpi=1200 if ext == "png" else None)
print("written")
