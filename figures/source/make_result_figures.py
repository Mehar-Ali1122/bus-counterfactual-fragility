"""Redraw the CSV-based figures of the manuscript (Figs. 3, 5, 6, 7, 8; numbering after the methodology figure was added as Fig. 2) at 600 dpi (PNG) and as vector PDF.
Usage: python make_result_figures.py <repository_root> <out_dir>
Every plotted value is read from the released result tables; the only derived quantity is the 95% CI of the mean
in Fig. 3c, computed exactly as in the internal notebook (1.96 * SD / sqrt(n) over valid queries)."""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REL, OUT = sys.argv[1], sys.argv[2]
T_IN = os.path.join(REL, "results/internal/tables"); T_EX = os.path.join(REL, "results/external/tables")
rd = lambda d, f: pd.read_csv(os.path.join(d, f))

W = 6.3  # inches = 16 cm, the printed width in the manuscript, so font sizes are true sizes
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42})
INK, INK2, GRID, BAND = "#191919", "#5c5c5c", "#e3e3e3", "#f3f3f3"
ARCH = {"CNN": ("ResNet-18", "#257de0"), "ViT": ("ViT-Tiny", "#00b894"), "ProtoNet": ("ProtoNet", "#f47230")}

def style(ax, ygrid=True):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK, length=3)
    if ygrid: ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)

def title(ax, s): ax.set_title(s, loc="left", fontweight="bold", color=INK, pad=6)

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=700, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

# ------------------------------------------------------------------ Fig. 3
s1 = rd(T_IN, "exp1_summary.csv").set_index(["split", "model"])
cfs = rd(T_IN, "exp3_cf_summary.csv").set_index(["model", "method"])
cfq = rd(T_IN, "exp3_cf_per_query.csv")
meths = [("LatentShift", "Latent\nshift"), ("Adam-K", "Adam-K"), ("NSGA-II-K", "NSGA-\nII-K")]
fig, a = plt.subplots(1, 3, figsize=(W, 2.6), gridspec_kw=dict(width_ratios=[1.05, 1, 1]))
archs = ["CNN", "ViT", "ProtoNet"]; w = 0.26
for k, m in enumerate(archs):
    lab, col = ARCH[m]
    x = np.arange(2) + w * (k - 1)
    v = [s1.loc[(sp, m), "auroc_mean"] for sp in ("official", "dedup")]; e = [s1.loc[(sp, m), "auroc_std"] for sp in ("official", "dedup")]
    a[0].bar(x, v, w * 0.9, color=col, edgecolor="white", lw=0.8, zorder=2)
    a[0].errorbar(x, v, yerr=e, fmt="none", ecolor=INK, elinewidth=1.3, capsize=3, capthick=1.3, zorder=3)
a[0].set_xticks(range(2)); a[0].set_xticklabels(["Official\nsplit", "De-duplicated\nsplit"]); a[0].set_ylim(0.4, 1.0)
a[0].set_ylabel("Test AUROC"); title(a[0], "(a) Classification"); style(a[0])
cf_archs = ["CNN", "ProtoNet"]; w2 = 0.36
for k, m in enumerate(cf_archs):
    lab, col = ARCH[m]
    x = np.arange(3) + w2 * (k - 0.5)
    v = [100 * cfs.loc[(m, me), "any_valid_mean"] for me, _ in meths]
    a[1].bar(x, v, w2 * 0.9, color=col, edgecolor="white", lw=0.8, zorder=2)
    for xi, (me, _) in zip(x, meths):
        q = cfq[(cfq.model == m) & (cfq.method == me)].knn_plaus.dropna()
        mu, ci = q.mean(), 1.96 * q.std() / np.sqrt(len(q))
        a[2].errorbar(xi, mu, yerr=ci, fmt="o", color=col, ms=7.5, mec="white", mew=0.9, ecolor=col, elinewidth=1.6,
                      capsize=3.5, capthick=1.6, zorder=3)
a[1].set_ylim(0, 105); a[1].set_ylabel("Queries with a valid\ncounterfactual (%)"); title(a[1], "(b) Validity")
a[2].set_ylabel("Relative latent kNN distance\n(lower = more realistic)"); title(a[2], "(c) Realism")
for ax in a[1:]:
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in meths]); style(ax)
hs = [Patch(facecolor=ARCH[m][1], label=ARCH[m][0]) for m in archs]
fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
save(fig, "Fig3")

# ------------------------------------------------------------------ Figs. 4 and 6
SIG = [("margin", "Margin", "#a3a3a3", "o", True, 6.0),
       ("ensemble std", "Ensemble SD", "#a3a3a3", "^", True, 6.5),
       ("trust score", "Trust score", "#257de0", "D", True, 6.0),
       ("flip cost", "Flip cost", "#f47230", "o", True, 7.5),
       ("combined base", "Combined base", INK, "s", False, 6.0),
       ("combined base + CF", "Combined base + CF", INK, "s", True, 6.0)]

def detection(df, gcol, groups, glabels, name):
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75), sharey=True)
    n = len(SIG); span = 0.8; step = span / n
    for k, (ax, m) in enumerate(zip(axes, archs)):
        for gi in range(len(groups)):
            if gi % 2 == 0: ax.axvspan(gi - 0.5, gi + 0.5, color=BAND, lw=0, zorder=0)
        ax.axhline(0.5, color=INK2, lw=0.9, ls=(0, (2.5, 2)), zorder=1)
        for si, (key, lab, col, mk, filled, ms) in enumerate(SIG):
            for gi, g in enumerate(groups):
                r = df[(df.arch == m) & (df[gcol] == g) & (df.signal == key)]
                assert len(r) == 1, (m, g, key)
                mu, sd = float(r.auroc_mean.iloc[0]), float(r.auroc_std.iloc[0])
                x = gi - span / 2 + step * (si + 0.5)
                ax.plot([x, x], [mu - sd, mu + sd], color=col, lw=1.6, solid_capstyle="round", zorder=2)
                ax.plot(x, mu, marker=mk, ms=ms, mfc=col if filled else "white", mec="white" if filled else col,
                        mew=0.9 if filled else 1.4, ls="none", zorder=3)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(glabels); ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.set_ylim(0.44, 0.96); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9]); style(ax)
        ax.tick_params(axis="x", length=0)
        title(ax, f"({'abc'[k]}) {ARCH[m][0]}")
    axes[0].set_ylabel("Error-detection AUROC")
    axes[0].text(-0.44, 0.508, "chance", fontsize=7, color=INK2, va="bottom")
    hs = [Line2D([], [], marker=mk, ms=ms, mfc=col if f else "white", mec="white" if f else col, mew=0.9 if f else 1.4,
                 color=col, lw=1.6, label=lab) for _, lab, col, mk, f, ms in SIG]
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, columnspacing=1.6, handletextpad=0.4,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.5)
    save(fig, name)

detection(rd(T_IN, "exp5_detection_summary.csv"), "cond", ["clean", "speckle", "blur", "low contrast"],
          ["Clean", "Speckle", "Blur", "Low\ncontrast"], "Fig5")
detection(rd(T_EX, "ext_detection_summary.csv"), "dataset", ["internal", "BUS-BRA", "BrEaST"],
          ["Internal\n(clean)", "BUS-BRA", "BrEaST"], "Fig7")

# ------------------------------------------------------------------ Figs. 5 and 7
def fmt(v): return f"{v:+.2f}".replace("-", "\u2212")
def ci(v): return f"{v:.2f}".replace("-", "\u2212")

def h2_axes(ax, xlab=True):
    ax.axhline(0, color=INK, lw=1.0, zorder=1)
    style(ax); ax.grid(axis="x", color=GRID, lw=0.7)
    if xlab: ax.set_xlabel("Error-detection AUROC of the margin (confidence reliability)")
    ax.set_ylabel("\u0394AUROC from adding\ncounterfactual signals")

def annotate(ax, h):
    ax.text(0.985, 0.97, f"Spearman \u03c1 = {fmt(h['spearman_rho'])} (95% CI {ci(h['rho_ci_lo'])} to {ci(h['rho_ci_hi'])})\n"
            "H2 predicted \u03c1 < 0", transform=ax.transAxes, va="top", ha="right", fontsize=7.8, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=0.8))

COND = {"clean": "o", "speckle": "s", "blur": "^", "low contrast": "D"}
d5 = rd(T_IN, "exp5_delta_per_setting.csv"); h5 = rd(T_IN, "exp5_hypothesis_tests.csv").iloc[0]
fig, ax = plt.subplots(figsize=(W, 3.3))
for _, r in d5.iterrows():
    col = ARCH[r.arch][1]
    ax.plot([r.margin_auroc] * 2, [r.ci_lo, r.ci_hi], color=col, lw=1.3, alpha=0.55, solid_capstyle="round", zorder=2)
    ax.plot(r.margin_auroc, r.delta_auroc, marker=COND[r.cond], ms=7, mfc=col, mec="white", mew=0.9, ls="none", zorder=3)
h2_axes(ax); ax.set_ylim(-0.065, 0.13); annotate(ax, h5)
hs = [Line2D([], [], marker="o", ls="none", ms=7, mfc=ARCH[m][1], mec="white", label=ARCH[m][0]) for m in archs]
hs += [Line2D([], [], marker=mk, ls="none", ms=7, mfc="white", mec=INK, mew=1.2, label=c.capitalize()) for c, mk in COND.items()]
ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, title="Model and condition",
          title_fontproperties=dict(weight="bold", size=8))
fig.tight_layout(); save(fig, "Fig6")

d7 = rd(T_EX, "ext_delta_per_setting.csv"); d7 = d7[d7.dataset.isin(["BUS-BRA", "BrEaST"])]
h7 = rd(T_EX, "ext_hypothesis_tests.csv").iloc[0]
assert h7["analysis"].startswith("H1/H2 external, all sets")
DS = {"BUS-BRA": "s", "BrEaST": "D"}
fig, ax = plt.subplots(figsize=(W, 3.3))
ax.plot(d5.margin_auroc, d5.delta_auroc, marker="o", ms=5, mfc="#c9c9c9", mec="white", mew=0.6, ls="none", zorder=1)
for _, r in d7.iterrows():
    col = ARCH[r.arch][1]
    ax.plot([r.margin_auroc] * 2, [r.ci_lo, r.ci_hi], color=col, lw=1.4, alpha=0.6, solid_capstyle="round", zorder=2)
    ax.plot(r.margin_auroc, r.delta_auroc, marker=DS[r.dataset], ms=7.5, mfc=col, mec="white", mew=0.9, ls="none", zorder=3)
h2_axes(ax); ax.set_ylim(-0.04, 0.085); annotate(ax, h7)
hs = [Line2D([], [], marker="o", ls="none", ms=7, mfc=ARCH[m][1], mec="white", label=ARCH[m][0]) for m in archs]
hs += [Line2D([], [], marker=mk, ls="none", ms=7, mfc="white", mec=INK, mew=1.2, label=dn) for dn, mk in DS.items()]
hs += [Line2D([], [], marker="o", ls="none", ms=5.5, mfc="#c9c9c9", mec="white", label="Internal run\n(36 settings)")]
ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, title="Model and test set",
          title_fontproperties=dict(weight="bold", size=8))
fig.tight_layout(); save(fig, "Fig8")
print("ok")
