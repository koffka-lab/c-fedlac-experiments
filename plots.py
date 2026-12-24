"""Build four vector figures from the published CSV tables, without simulation.

Run with python plots.py. No smoothing, reconstructed traces or random sampling.
"""
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC, OUT = ROOT / "results", ROOT / "figures"
DATA = {"c10": "CIFAR-10", "c100": "CIFAR-100", "tiny": "Tiny ImageNet"}
METHOD = "C-FedLAC"
BASE = ["PPO-L", "FedPPO", "Hu", "ELCS", "Hermes", "FedCS", "Oort",
        "Random", "Rotation", "MaxAge", "UniformMenu"]
ALL = [METHOD] + BASE + ["NoGuard", "NoAge", "NoDual"]
SCENARIOS = ["nominal", "matched", "exact", "tight", "shock", "overload"]
W = 6.35
INK, SOFT, GRID = "#162D42", "#40586A", "#D8E2EA"
BLUE, ORANGE, TEAL, PURPLE, SLATE = "#005A9C", "#C25000", "#007B65", "#9B478A", "#586573"
STAMP = datetime(2026, 12, 23, tzinfo=timezone.utc)

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": SOFT,
    "axes.linewidth": .55, "axes.labelcolor": INK, "axes.labelsize": 8,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlepad": 6,
    "xtick.labelsize": 7.3, "ytick.labelsize": 7.3,
    "xtick.color": SOFT, "ytick.color": SOFT,
    "xtick.major.size": 2.5, "xtick.major.width": .55, "ytick.major.size": 0,
    "axes.axisbelow": True, "legend.frameon": False,
    "legend.fontsize": 7.9, "grid.color": GRID, "grid.linewidth": .5,
    "lines.dash_capstyle": "butt", "lines.solid_capstyle": "round",
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 9,
    "savefig.facecolor": "white", "savefig.transparent": False,
})


def finish(fig, stem, title):
    fig.canvas.draw()
    ext = fig.get_tightbbox(fig.canvas.get_renderer()).extents
    width, height = fig.get_size_inches()
    if min(ext[0], ext[1], width-ext[2], height-ext[3]) < -.01:
        raise ValueError(f"Content outside {stem} page: {ext}")
    fig.savefig(OUT / (stem + ".pdf"), metadata={
        "Title": title, "Creator": "Matplotlib", "Producer": "Matplotlib",
        "CreationDate": STAMP, "ModDate": STAMP})
    plt.close(fig)


def validate_runs():
    r = pd.read_csv(SRC / "runs.csv")
    assert len(r) == 3*6*15*12 and r.joint.isin([0, 1]).all()
    assert set(r.dataset) == set(DATA) and set(r.method) == set(ALL)
    assert set(r.scenario) == set(SCENARIOS) and r.seed.nunique() == 12
    assert not r.duplicated(["dataset", "scenario", "method", "seed"]).any()
    assert (r.joint == r.five*r.hard*r.service).all()
    return r


def learning():
    curves = pd.read_csv(SRC / "curves.csv.gz")
    c = curves.loc[curves.scenario == "nominal"]
    assert len(c) == len(DATA)*len(ALL)*100
    style = {
        METHOD: (BLUE, "-", "o", 1.55, 0, 4),
        "UniformMenu": (ORANGE, (0, (3, 2.5)), "D", 1.10, 5, 5),
        "MaxAge": (TEAL, "-", "^", 1.05, 9, 3),
        "FedPPO": (PURPLE, (0, (5, 1.4)), "s", 1.1, 12, 2),
        "Hu": (SLATE, (0, (1.4, 1.25)), "v", 1.10, 15, 1),
    }
    ranges = {"c10": ((26, 57), [30, 35, 40, 45, 50, 55]),
              "c100": ((4.5, 24), [5, 10, 15, 20]),
              "tiny": ((1.7, 9.25), [2, 4, 6, 8])}
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.69))
    fig.subplots_adjust(left=.09, bottom=.19, right=.973, top=.753, wspace=.23)
    for ax, (ds, title) in zip(axs, DATA.items()):
        data = c[c.dataset == ds].pivot(index="t", columns="method", values="val_acc")
        np.testing.assert_array_equal(data.index, np.arange(1, 101))
        lim, ticks = ranges[ds]
        for label, (col, ls, marker, lw, phase, z) in style.items():
            y = 100 * data[label]
            assert y.between(*lim).all()
            ax.plot(data.index, y, color=col, ls=ls, marker=marker,
                    markevery=(phase, 19), ms=3.0, mfc="white", mew=.85, lw=lw,
                    zorder=z, label=label)
        ax.set(xlim=(0, 101), xticks=[1, 25, 50, 75, 100], ylim=lim, yticks=ticks)
        ax.set_title(title)
        ax.grid(axis="y")
        ax.tick_params(axis="y", pad=3)
    axs[0].set_ylabel("Control-set accuracy (%)", labelpad=5)
    fig.text(.53, .032, "Communication round", ha="center", fontsize=8.5)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center",
               ncol=5, bbox_to_anchor=(.51, .995), handlelength=2.15,
               columnspacing=1.35, handletextpad=.48)
    finish(fig, "learning", "Mean nominal control-set accuracy by round")


def contrasts(runs):
    p = pd.read_csv(SRC / "paired.csv")
    p = p[(p.family == "main") & (p.metric == "accuracy") &
          p.scenario.isin(["nominal", "matched"])]
    assert len(p) == 3*2*len(BASE)
    rows = np.arange(len(BASE))
    fig, axs = plt.subplots(1, 3, figsize=(W, 4.16))
    fig.subplots_adjust(left=.182, bottom=.147, top=.838, right=.98, wspace=.12)
    styles = [("nominal", -.165, BLUE, "o"), ("matched", .165, ORANGE, "s")]
    for k, (ax, (ds, title)) in enumerate(zip(axs, DATA.items())):
        # Smooth signed compression preserves a visible, continuous neighbourhood
        # of zero while retaining the largest interval on the same scale.
        ax.set_xscale("asinh", linear_width=.4)
        ax.set_xlim(-.52, 14)
        ax.set_xticks([-.4, 0, .5, 2, 5, 12], ["−0.4", "0", "0.5", "2", "5", "12"])
        ax.minorticks_off()
        ax.set_ylim(len(BASE)-.5, -.5)
        for y in rows[::2]:
            ax.axhspan(y-.5, y+.5, color="#F0F5F8", lw=0, zorder=-1)
        ax.grid(axis="x")
        ax.axvline(0, color=SOFT, lw=.9, zorder=1)
        for scenario, dy, col, marker in styles:
            a = p[(p.dataset == ds) & (p.scenario == scenario)].set_index("baseline").loc[BASE]
            z = runs[(runs.dataset == ds) & (runs.scenario == scenario)]
            means = z.groupby("method").accuracy.mean()
            np.testing.assert_allclose(a.difference, 100*(means[METHOD]-means[BASE]), atol=1e-8)
            assert (a.low <= a.difference).all() and (a.high >= a.difference).all()
            assert a.low.min() > -.52 and a.high.max() < 14
            x = a.difference.to_numpy()
            dx = np.stack([x-a.low, a.high-x])
            ax.errorbar(x, rows+dy, xerr=dx, fmt=marker, ms=3.55,
                        mec=col, mfc=col if scenario=="nominal" else "white",
                        mew=.85, ecolor=col, color=col, elinewidth=.95,
                        capsize=1.45, capthick=.78, zorder=3)
        ax.set_title(title)
        ax.set_yticks(rows, BASE if k == 0 else [""]*len(BASE))
        ax.tick_params(axis="y", pad=5, labelsize=8.0, colors=INK)
        ax.tick_params(axis="x", pad=2, labelsize=7.0)
    handles = [Line2D([], [], marker=m, lw=1, ms=4, color=c,
                      mfc=c if s == "nominal" else "white", label=s.title())
               for s, _, c, m in styles]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(.568,.995),
               columnspacing=2, fontsize=8.4, handlelength=1.9, handletextpad=.6)
    fig.text(.551, .028, "Test accuracy, C-FedLAC minus baseline (percentage points, asinh scale)",
             ha="center", fontsize=8)
    finish(fig, "contrasts", "Paired test accuracy differences and pointwise 95% intervals")


def stress(runs):
    table = runs.groupby(["method","scenario"]).joint.agg(["sum","size"])
    assert (table["size"] == 36).all()
    matrix = table["sum"].unstack().loc[ALL, SCENARIOS].to_numpy(dtype=int)
    cmap = LinearSegmentedColormap.from_list("attainment",
        ["#F2F6F9", "#C3DEEB", "#7AB6CE", "#327FA5", "#093E65"], N=256)
    fig, ax = plt.subplots(figsize=(W, 4.64))
    fig.subplots_adjust(left=.181, right=.985, top=.92, bottom=.133)
    # QuadMesh keeps cell fills vectorised in the PDF.
    mesh = ax.pcolormesh(matrix, cmap=cmap, vmin=0, vmax=36, edgecolors="white", lw=.95)
    ax.set_yticks(np.arange(len(ALL))+.5, ALL)
    ax.set_xticks(np.arange(len(SCENARIOS))+.5, [s.title() for s in SCENARIOS])
    ax.tick_params(axis="both", length=0, pad=6, labelsize=8.2, colors=INK)
    ax.xaxis.tick_top()
    for t in ax.get_xticklabels(): t.set_fontweight("bold")
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.spines["bottom"].set_visible(False)
    ax.invert_yaxis()
    for i, j in np.ndindex(matrix.shape):
        v = matrix[i, j]
        ax.text(j+.5, i+.5, str(v), ha="center", va="center", fontsize=8.1,
                color="white" if v >= 25 else INK)
    for i in [1, 12]:
        ax.axhline(i, color="white", lw=2.5)
    ax.axvline(2, color="white", lw=2.5)
    fig.text(.181,.051,"Runs meeting all requirements (out of 36)", ha="left",
             va="center", fontsize=8.1)
    scale = fig.add_axes([.652,.063,.307,.021])
    cb = fig.colorbar(mesh, cax=scale, orientation="horizontal", ticks=[0,9,18,27,36])
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.ax.tick_params(length=0, pad=2)
    finish(fig, "stress", "Joint attainment by scenario and method, out of 36 runs")


def frontier():
    f = pd.read_csv(SRC / "frontier.csv")
    ds, caps = [6,7,8,10,12], [9,15]
    assert set(f.deadline) == set(ds) and set(f.cap) == set(caps)
    assert len(f) == 480*len(ds)*len(caps)
    assert not f.duplicated(["seed","pool","deadline","cap"]).any()
    assert f.groupby(["seed","pool"]).size().eq(len(ds)*len(caps)).all()
    assert (f.optimal >= f.equal).all()
    colors = {0: "#E2E8ED", 5: "#9AD1DB", 6: "#387B9D", 7: "#103C61"}
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.52))
    fig.subplots_adjust(left=.15, right=.863, top=.767, bottom=.16, wspace=.53)
    for i, (ax, cap) in enumerate(zip(axs, caps)):
        ax.set_xlim(0,480)
        ax.set_ylim(4.5,-.5)
        ax.set_xticks([0,120,240,360,480])
        ax.set_yticks([])
        ax.set_title(f"{cap} J energy cap", pad=19)
        ax.tick_params(axis="x", pad=2)
        ax.text(.5,1.035,"Pools by maximum size", ha="center", va="bottom",
                fontsize=7.1, color=SOFT, transform=ax.transAxes)
        for x, label in [(1.119,"≥5"),(1.341,"Gain")]:
            ax.text(x,1.035,label, ha="center", va="bottom", fontsize=7.3,
                    color=SOFT, transform=ax.transAxes)
        for j, d in enumerate(ds):
            rows = f[(f.cap == cap) & (f.deadline == d)]
            assert len(rows) == 480
            if j:
                ax.axhline(j-.5, color=GRID, linewidth=.5)
            if not i:
                ax.text(-.283, j, f"{d} s", ha="right", va="center", fontsize=8,
                        fontweight="bold", transform=ax.get_yaxis_transform())
            for key, delta, short in [("equal",-.183,"Equal"),("optimal",.183,"Opt.")]:
                y = j+delta
                if not i:
                    ax.text(-.042, y, short, ha="right", va="center", fontsize=7.25,
                            color=SOFT, transform=ax.get_yaxis_transform())
                left = 0
                for size, color in colors.items():
                    n = int((rows[key] == size).sum())
                    if n:
                        ax.barh(y, n, height=.326, left=left, color=color, lw=0)
                        if n >= 94:
                            ax.text(left+n/2, y, str(n), ha="center", va="center",
                                    color="white" if size >= 6 else INK, fontsize=6.9)
                    left += n
                assert left == 480
                ax.text(1.119,y,str((rows[key] >= 5).sum()),ha="center",va="center",
                        fontsize=7.35, transform=ax.get_yaxis_transform())
            ax.text(1.341, j, str((rows.optimal>rows.equal).sum()), color=ORANGE,
                    ha="center",va="center",fontsize=8, fontweight="bold",
                    transform=ax.get_yaxis_transform())
    labels = ["No set of 5–7", "5 clients", "6 clients", "7 clients"]
    fig.legend(handles=[Patch(color=c, label=l) for c,l in zip(colors.values(),labels)],
               loc="upper center", bbox_to_anchor=(.5,.998), ncol=4, handlelength=1.2,
               handletextpad=.48, columnspacing=1.6)
    fig.text(.5, .026, "Number of ten-client pools", ha="center", fontsize=8.4)
    finish(fig, "frontier", "Feasible set sizes and strict gains under optimal bandwidth allocation")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    runs = validate_runs()
    learning()
    contrasts(runs)
    stress(runs)
    frontier()
