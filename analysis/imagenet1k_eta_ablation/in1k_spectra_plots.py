"""Spectrum figures for the ImageNet-1K runs, drawn with figure1_plots.py's functions (same layouts as ImageNet-100).

    python in1k_spectra_plots.py [--spectra results/spectra] [--out results]

Only the styling differs: colour-blind-safe colours (blue / orange / purple / grey, no green), a line style per series,
Computer Modern fonts, and the official DeiT-S weights (if their .npz exists) as an extra reference.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet100_eta_ablation"))   # figure1_plots.py is shared
import figure1_plots as f  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

BLUE, ORANGE, PURPLE, GREY = "#0072B2", "#E69F00", "#7B5EA7", "#555555"
f.ETA_COLORS = [BLUE, ORANGE]
f.DEIT_STYLE = {"color": GREY, "linestyle": "--"}
f.DEIT_OFFICIAL_STYLE = {"color": "#999999", "linestyle": ":"}
f.CANDIDATES = [("K_full", "K = Φq F_Xᵀ F_X Φkᵀ", BLUE, "-"), ("E_L_Rt", "E Λ Rᵀ", ORANGE, "-"),
                ("E_L2N_Rt", "E (Λ²/N) Rᵀ", ORANGE, "--"), ("softmax_qk", "softmax(q kᵀ/8)", PURPLE, "-.")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spectra", default=os.path.join(HERE, "results", "spectra"))
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    a = p.parse_args()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"], "mathtext.fontset": "cm",
                         "axes.unicode_minus": False, "font.size": 14, "axes.titlesize": 15, "legend.fontsize": 12,
                         "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "axes.edgecolor": "#8a8986"})
    figures = os.path.join(a.out, "figures")
    os.makedirs(figures, exist_ok=True)
    primal, others = f.load_runs(a.spectra, "K_full")
    for r in primal:                                     # second cue besides colour: eta = 0.5 dash-dot
        if r.eta == 0.5:
            r.style = {"color": ORANGE, "linestyle": "-."}
    reference = next((r for r in others if r.meta["model"] == "deit"), None)
    official = next((r for r in others if r.meta["model"] == "deit_official"), None)
    models = [m for m in (reference, official) if m is not None] + primal
    for run in primal:
        f.fig1(run, reference, "c", os.path.join(figures, "fig1_{}.png".format(run.name)))
    for run in others:
        f.fig1(run, None, "c", os.path.join(figures, "fig1_{}.png".format(run.name)))
    f.per_layer(models, "c", os.path.join(figures, "per_layer_c.png"))
    f.ranks_by_layer(models, os.path.join(figures, "ranks_by_layer.png"))
    save = Figure.savefig                                # zoom the candidates plot: all its curves reach c = 1 by index 40
    Figure.savefig = lambda fig, *args, **kw: ([ax.set_xlim(-1, 40) for ax in fig.axes], save(fig, *args, **kw))
    f.primal_candidates(primal, reference, "c", os.path.join(figures, "primal_candidates.png"))
    Figure.savefig = save
    f.summary_csv(primal + others, os.path.join(a.out, "spectra_summary.csv"))
    print("wrote", figures)


if __name__ == "__main__":
    main()
