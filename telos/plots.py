"""Figures for the README. Needs matplotlib."""

import os

import numpy as np

from . import capital, tsvf

TEAL = "#0F766E"
GREY = "#9AA3AD"
ORANGE = "#C76A1E"
INK = "#1F2933"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(alpha=0.25, lw=0.6)


def fan(out, M=4000, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = capital.simulate("self_mod", M=M, seed=seed)
    F = h.reached()
    t = np.arange(h.params.T + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    ax = axes[0]
    for i in np.where(~F)[0][:60]:
        ax.plot(t, h.a[i], color=GREY, lw=0.6, alpha=0.5)
    for i in np.where(F)[0][:60]:
        ax.plot(t, h.a[i], color=TEAL, lw=0.6, alpha=0.6)
    ax.axhline(h.params.terminal, color=INK, lw=1, ls="--")
    ax.set_xlabel("step", color=INK)
    ax.set_ylabel("machinic share of capital", color=INK)
    ax.set_title("Self-modifying regime: 120 of %d histories" % M, fontsize=10, color=INK)
    _style(ax)
    ax = axes[1]
    ax.plot(t, h.a[F].mean(0), color=TEAL, lw=2, label="histories that reach the end state")
    ax.plot(t, h.a[~F].mean(0), color=GREY, lw=2, label="histories that do not")
    ax.plot(t, h.a.mean(0), color=INK, lw=1, ls=":", label="all histories")
    ax.set_xlabel("step", color=INK)
    ax.set_title("Same histories, sorted by how they end", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _style(ax)
    fig.tight_layout()
    path = os.path.join(out, "fan.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def readability(out, M=4000, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    for cap, col in ((0.9, TEAL), (0.0, ORANGE)):
        h = capital.simulate("self_mod", M=M, params=capital.Params(capture=cap), seed=seed)
        tel = capital.teleology(h, step=5)
        ax.plot(tel["t"], tel["auc"], color=col, lw=2,
                label="capture %.1f (%.0f%% reach the end)" % (cap, 100 * tel["reached"]))
    ax.axhline(0.8, color=INK, lw=0.8, ls="--")
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("step", color=INK)
    ax.set_ylabel("how well step t predicts the ending (AUC)", color=INK)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _style(ax)
    fig.tight_layout()
    path = os.path.join(out, "readability.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def weak(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    psi = tsvf.qubit(np.pi / 4)
    eps = np.geomspace(0.005, 0.8, 60)
    wv = [tsvf.weak_value(tsvf.SZ, psi, tsvf.qubit(-np.pi / 4 + e)).real for e in eps]
    pp = [tsvf.pointer(tsvf.SZ, psi, tsvf.qubit(-np.pi / 4 + e), g=0.001)[0] for e in eps]
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    ax.loglog(eps, wv, color=TEAL, lw=2, label="weak value of the spin")
    ax.loglog(eps, pp, color=ORANGE, lw=2, label="chance the post-selection succeeds")
    ax.axhline(1, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("how far the future state is from orthogonal (radians)", color=INK)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    path = os.path.join(out, "weak.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(out="docs", M=4000, seed=0):
    os.makedirs(out, exist_ok=True)
    return [fan(out, M, seed), readability(out, M, seed), weak(out)]
