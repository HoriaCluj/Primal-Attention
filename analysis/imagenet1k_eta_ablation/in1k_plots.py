"""Figures for the ImageNet-1K runs (DeiT-S, Primal.+ at eta = 0.05 and 0.5) from the training logs only (CPU, seconds).

    python in1k_plots.py [--in1k results] [--in100 ../imagenet100_eta_ablation/results/raw_logs] [--out results/figures]

Reads log.txt, J_log.csv, W_log.csv and W_dirs.csv(.gz) per run (columns: see train_with_j_log.py). Colour-blind safe:
blue / orange / grey only (no red with green), and every series also has its own line style.
"""
import argparse
import collections
import csv
import gzip
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WD = 0.05                                   # --weight-decay default in main_combo.py
STEPS = {"in1k": 1251, "in100": 123}        # optimizer steps per epoch (Slurm output: "[0/1251]", "[0/123]")
BLUE, ORANGE, GREY, PURPLE, SKY = "#0072B2", "#E69F00", "#555555", "#7B5EA7", "#56B4E9"
RUNS = [  # name, label, colour, line style
    ("deit_seed0", "DeiT-S", GREY, "--"),
    ("primal_eta0.05_seed0", "Primal.+ η = 0.05", BLUE, "-"),
    ("primal_eta0.5_seed0", "Primal.+ η = 0.5", ORANGE, "-."),
]
PRIMAL = RUNS[1:]
CMAP = "cividis"                            # sequential, colour-blind safe

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 11.5,
    "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3",
    "grid.linewidth": 0.7, "lines.linewidth": 1.6, "figure.constrained_layout.use": True, "savefig.dpi": 200, "figure.dpi": 100,
})


def load_log(d):
    return [json.loads(line) for line in open(os.path.join(d, "log.txt"))]


def load_csv(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return list(csv.DictReader(f))


def by_epoch(rows, key, agg=np.mean):
    """{epoch: agg(values over rows of that epoch)} as sorted arrays."""
    d = collections.defaultdict(list)
    for r in rows:
        d[int(r["epoch"])].append(float(r[key]))
    ep = np.array(sorted(d))
    return ep, np.array([agg(d[e]) for e in ep])


def per_head(rows, key):
    """epochs (E,), values (E, H)."""
    d = collections.defaultdict(dict)
    for r in rows:
        d[int(r["epoch"])][int(r["head"])] = float(r[key])
    ep = np.array(sorted(d))
    return ep, np.array([[d[e][h] for h in sorted(d[e])] for e in ep])


def dirs_matrix(rows, key):
    """epochs (E,), values (E, H, S) from W_dirs rows."""
    d = collections.defaultdict(dict)
    for r in rows:
        d[int(r["epoch"])][(int(r["head"]), int(r["direction"]))] = float(r[key])
    ep = np.array(sorted(d))
    H = 1 + max(h for h, _ in d[ep[0]])
    S = 1 + max(s for _, s in d[ep[0]])
    return ep, np.array([[[d[e][(h, s)] for s in range(S)] for h in range(H)] for e in ep])


def decay_exponent(log, steps):
    """x(e) = wd * steps * sum of lr over epochs 0..e: AdamW's decoupled decay alone scales a weight by exp(-x)."""
    lr = np.array([x["train_lr"] for x in log])
    return np.concatenate([[0.0], WD * steps * np.cumsum(lr)])   # index 0 = before training (epoch -1)


def legend(ax, **kw):
    ax.legend(frameon=False, handlelength=2.6, **kw)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_accuracy(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    deit = np.array([x["test_acc1"] for x in data["deit_seed0"]["log"]])
    for name, label, c, ls in RUNS:
        log = data[name]["log"]
        ep = np.arange(1, len(log) + 1)
        acc = np.array([x["test_acc1"] for x in log])
        axes[0].plot(ep, acc, color=c, ls=ls, label=label)
        axes[2].plot(ep, [x["test_loss"] for x in log], color=c, ls=ls, label=label)
        if name != "deit_seed0":
            axes[1].plot(ep, acc - deit, color=c, ls=ls, label=label)
    axes[0].set(title="Test top-1 (%)", xlabel="Epoch")
    axes[1].axhline(0, color=GREY, lw=1, ls="--")
    axes[1].set(title="Top-1 minus DeiT-S (points)", xlabel="Epoch", ylim=(-2.5, 3))
    axes[2].set(title="Test loss", xlabel="Epoch", ylim=(0.8, 3))
    ins = axes[0].inset_axes([0.45, 0.12, 0.5, 0.42])
    for name, label, c, ls in RUNS:
        acc = [x["test_acc1"] for x in data[name]["log"]]
        ins.plot(np.arange(1, 301)[250:], acc[250:], color=c, ls=ls)
    ins.set_title("epochs 251–300", fontsize=11.5)
    ins.tick_params(labelsize=8)
    legend(axes[2], loc="upper right")
    legend(axes[1], loc="upper right")
    save(fig, out, "accuracy.png")


def fig_j(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for name, label, c, ls in PRIMAL:
        J, log = data[name]["J"], data[name]["log"]
        ep, jabs = by_epoch(J, "J_abs_mean")
        axes[0].semilogy(ep + 1, jabs, color=c, ls=ls, label=label)
        ep, jbar = by_epoch(J, "Jbar_sq")
        axes[1].semilogy(ep + 1, jbar, color=c, ls=ls, lw=0.6, alpha=0.35)
        axes[1].semilogy(np.arange(1, len(log) + 1), [x["train_loss_ksvd"] for x in log], color=c, ls=ls,
                         lw=1.8, label=label)
        ep, res = by_epoch(J, "residual_aggregate")
        axes[2].semilogy(ep + 1, res, color=c, ls=ls, label=label)
    axes[0].set(title="$|J|$ per head, mean over heads", xlabel="Epoch")
    axes[1].set(title="KSVD term $\\bar J^2$ in the training loss", xlabel="Epoch")
    axes[1].text(0.97, 0.97, "thick: epoch mean in train loss\nfaint: 32 fixed val images", transform=axes[1].transAxes,
                 ha="right", va="top", fontsize=11, color=GREY)
    axes[2].axhline(1, color=GREY, lw=1, ls="--")
    axes[2].set(title="KKT residual $(\\|G_e\\|^2+\\|G_r\\|^2)/(\\|W_e\\|^2+\\|W_r\\|^2)$", xlabel="Epoch")
    legend(axes[0])
    legend(axes[1], loc="lower left")
    legend(axes[2])
    save(fig, out, "J_kkt.png")


def fig_lambda(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for name, label, c, ls in PRIMAL:
        ep, lam = dirs_matrix(data[name]["dirs"], "lambda_abs")
        flat = lam.reshape(len(ep), -1)
        q10, q50, q90 = np.percentile(flat, [10, 50, 90], axis=1)
        axes[0].fill_between(ep + 1, q10, q90, color=c, alpha=0.18, lw=0)
        axes[0].semilogy(ep + 1, flat.max(1), color=c, ls=ls, label=label + ": max")
        axes[0].semilogy(ep + 1, q50, color=c, ls=":", label=label + ": median (band 10–90%)")
        ep, nz = by_epoch(data[name]["J"], "lambda_near_zero", np.sum)
        axes[1].plot(ep + 1, nz, color=c, ls=ls, label=label)
    axes[0].set(title="$|\\lambda_l|$, all 6 × 96 values", xlabel="Epoch", ylim=(1e-12, 3))
    axes[1].axhline(576, color=GREY, lw=1, ls="--")
    axes[1].set(title="Number of $|\\lambda_l| < 10^{-3}$ (of 576)", xlabel="Epoch", xlim=(0, 120))
    legend(axes[0], fontsize=10.5, loc="lower left")
    legend(axes[1], loc="lower right")
    save(fig, out, "lambda.png")


def fig_lambda_wd(data, in100, out):
    """Weight-decay test. max |lambda| (over heads and directions) against x = wd * steps * sum(lr): AdamW's decoupled
    decay alone multiplies every weight by exp(-x); with eta = 0, Lambda gets no other gradient (it is not in the
    forward pass), so the eta = 0 run is the control."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    series = []
    styles100 = {"0": ("-", 2.2), "0.05": ("--", 1.4), "0.5": ("-.", 1.4), "1": (":", 1.7)}
    for eta, (ls, lw) in styles100.items():
        d = os.path.join(in100, "primal_eta{}_seed0".format(eta))
        if os.path.isdir(d):
            series.append(("ImageNet-100, η = " + eta, ORANGE, ls, lw, load_log(d),
                           load_csv(os.path.join(d, "J_log.csv")), STEPS["in100"]))
    for name, label, c, ls in PRIMAL:
        series.append(("ImageNet-1K, " + label.split(" ", 1)[1], BLUE, ls, 1.8, data[name]["log"], data[name]["J"],
                       STEPS["in1k"]))
    xs = np.linspace(0, 10, 200)
    axes[0].semilogy(xs, np.exp(-xs), color="black", lw=3, alpha=0.3, label="weight decay alone: $e^{-x}$")
    ins = axes[0].inset_axes([0.56, 0.5, 0.42, 0.46])
    ins.plot(xs[:20], np.exp(-xs[:20]), color="black", lw=3, alpha=0.3)
    for label, c, ls, lw, log, J, steps in series:
        x = decay_exponent(log, steps)
        ep, mx = by_epoch(J, "lambda_abs_max", np.max)
        r = mx / mx[0]
        axes[0].semilogy(x[ep + 1], r, color=c, ls=ls, lw=lw, label=label)
        if steps == STEPS["in100"]:
            ins.plot(x[ep + 1], r, color=c, ls=ls, lw=lw)
        axes[1].semilogy(ep + 1, r / np.exp(-x[ep + 1]), color=c, ls=ls, lw=lw, label=label)
    ins.set(xlim=(0, 0.95), ylim=(0.2, 1.02))
    ins.text(0.04, 0.06, "ImageNet-100, zoom", transform=ins.transAxes, fontsize=11)
    ins.tick_params(labelsize=8)
    axes[0].set(title="max $|\\lambda|$ vs weight-decay exposure", ylim=(1e-9, 2), xlim=(0, 10),
                xlabel="$x = \\mathrm{wd}\\cdot\\mathrm{steps\\ per\\ epoch}\\cdot\\sum_{\\rm epochs}\\mathrm{lr}$",
                ylabel="max $|\\lambda|$ / initial value")
    axes[1].axhline(1, color="black", lw=3, alpha=0.3)
    axes[1].set(title="Shrinkage beyond weight decay: (max $|\\lambda|$ / initial) / $e^{-x}$", xlabel="Epoch",
                ylim=(1e-5, 3))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center", frameon=False, handlelength=2.6)
    save(fig, out, "lambda_weight_decay.png")


def fig_lambda_heatmap(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
    for ax, (name, label, c, ls) in zip(axes, PRIMAL):
        ep, lam = dirs_matrix(data[name]["dirs"], "lambda_abs")
        m = np.log10(np.clip(lam.mean(1), 1e-12, None))      # mean over heads
        order = np.argsort(-m[0])                             # directions sorted by initial value
        im = ax.imshow(m[:, order].T, aspect="auto", origin="lower", cmap=CMAP, vmin=-12, vmax=0,
                       extent=[ep[0] + 0.5, ep[-1] + 1.5, -0.5, m.shape[1] - 0.5])
        ax.set(title=label, xlabel="Epoch")
        ax.grid(False)
    axes[0].set_ylabel("Direction $l$ (by initial $|\\lambda_l|$)")
    cb = fig.colorbar(im, ax=axes, pad=0.01)
    cb.set_label("$\\log_{10}|\\lambda_l|$, mean over heads")
    save(fig, out, "lambda_heatmap.png")


def fig_w_norms(data, out):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.6), sharex=True)
    for col, (key, title) in enumerate([("fro", "Frobenius norm"), ("eff_rank", "Effective rank (of 96)")]):
        for row, w in enumerate(["we", "wr"]):
            ax = axes[row, col]
            for name, label, c, ls in PRIMAL:
                ep, v = per_head(data[name]["W"], "{}_{}".format(w, key))
                ax.fill_between(ep + 1, v.min(1), v.max(1), color=c, alpha=0.18, lw=0)
                ax.plot(ep + 1, v.mean(1), color=c, ls=ls, label=label)
            ax.set_title("$W_{}$: {}".format("e" if w == "we" else "r", title))
    legend(axes[0, 0], loc="upper right")
    for row, (w, other) in enumerate([("we", "W_e"), ("wr", "W_r")]):
        ax = axes[row, 2]
        for name, label, c, ls in PRIMAL:
            ep, a = per_head(data[name]["W"], "we_fro")
            ep, b = per_head(data[name]["W"], "wr_fro")
            ratio = (a / b) if w == "we" else (b / a)
            ax.plot(ep + 1, ratio.mean(1), color=c, ls=ls, label=label)
        ax.axhline(1, color=GREY, lw=1, ls="--")
        ax.set_title("$\\|W_e\\|/\\|W_r\\|$" if w == "we" else "Effective rank: $W_e$ minus $W_r$")
        if w == "wr":
            ax.cla()
            for name, label, c, ls in PRIMAL:
                ep, a = per_head(data[name]["W"], "we_eff_rank")
                ep, b = per_head(data[name]["W"], "wr_eff_rank")
                ax.plot(ep + 1, (a - b).mean(1), color=c, ls=ls, label=label)
            ax.axhline(0, color=GREY, lw=1, ls="--")
            ax.set_title("Effective rank: $W_e$ minus $W_r$")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    save(fig, out, "We_Wr_norms.png")


def fig_coupling(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    head_ls = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
    for ax, (name, label, c, ls) in zip(axes[:2], PRIMAL):
        ep, tr = per_head(data[name]["W"], "trace_we_wr")
        for h in range(tr.shape[1]):
            ax.plot(ep + 1, tr[:, h], color=c, ls=head_ls[h], lw=1.1, alpha=0.85, label="head {}".format(h))
        ax.plot(ep + 1, tr.mean(1), color="black", lw=2.2, label="mean over heads")
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set(title="$\\mathrm{Tr}(W_e^\\top W_r)$ per head, " + label.split(" ", 1)[1], xlabel="Epoch")
        legend(ax, fontsize=10, ncol=2)
    ax = axes[2]
    width = 0.38
    for k, (name, label, c, ls) in enumerate(PRIMAL):
        ep, j = per_head(data[name]["J"], "J_mean")
        jf = j[-1]
        ax.bar(np.arange(len(jf)) + (k - 0.5) * width, jf, width, color=c, alpha=0.85 if k == 0 else 0.6,
               hatch=None if k == 0 else "//", edgecolor=c, label="{}: mean {:+.0e}".format(label, jf.mean()))
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set(title="Per-head $J$ at the last epoch", xlabel="Head", xticks=range(6))
    legend(ax, fontsize=11)
    save(fig, out, "We_Wr_coupling.png")


def fig_columns(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.2), sharex=True, sharey=True)
    vmax = 0
    mats = {}
    for name, label, c, ls in PRIMAL:
        for w in ("we_col_norm", "wr_col_norm"):
            ep, v = dirs_matrix(data[name]["dirs"], w)
            mats[name, w] = (ep, v.mean(1))
            vmax = max(vmax, np.percentile(v.mean(1), 99.5))
    for col, (name, label, c, ls) in enumerate(PRIMAL):
        order = np.argsort(mats[name, "we_col_norm"][1][-1] + mats[name, "wr_col_norm"][1][-1])   # largest on top
        for row, (w, wl) in enumerate([("we_col_norm", "W_e"), ("wr_col_norm", "W_r")]):
            ep, m = mats[name, w]
            im = axes[row, col].imshow(m[:, order].T, aspect="auto", origin="lower", cmap=CMAP, vmin=0, vmax=vmax,
                                       extent=[ep[0] + 0.5, ep[-1] + 1.5, -0.5, m.shape[1] - 0.5])
            axes[row, col].set_title("${}$ column norms, {}".format(wl, label))
            axes[row, col].grid(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Direction $l$ (sorted by final norm)")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    cb = fig.colorbar(im, ax=axes, pad=0.01)
    cb.set_label("$\\|w_{\\cdot,l}\\|$, mean over heads")
    save(fig, out, "We_Wr_columns.png")


def final_dirs(data, name):
    """Last-epoch per-direction column norms (mean over heads) and the shared output weights."""
    D = data[name]["dirs"]
    v = {k: dirs_matrix(D, k)[1][-1] for k in ("we_col_norm", "wr_col_norm", "cw_e_norm", "cw_r_norm")}
    return v["we_col_norm"].mean(0), v["wr_col_norm"].mean(0), v["cw_e_norm"][0], v["cw_r_norm"][0]


def fig_dominant(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for name, label, c, ls in PRIMAL:
        we, wr, ce, cr = final_dirs(data, name)
        k = np.arange(1, len(we) + 1)
        axes[0].plot(k, np.sort(we)[::-1], color=c, ls=ls, marker="o", ms=3, label=label + ": $W_e$")
        axes[0].plot(k, np.sort(wr)[::-1], color=c, ls=":", marker="^", ms=3, label=label + ": $W_r$")
        axes[1].scatter(we, wr, s=16, color=c, marker="o" if c == BLUE else "^", alpha=0.8, label=label)
        axes[2].scatter(ce, cr, s=16, color=c, marker="o" if c == BLUE else "^", alpha=0.8, label=label)
    axes[0].set(title="Column norms, sorted (last epoch, mean over heads)", xlabel="Rank of direction",
                ylabel="$\\|w_{\\cdot,l}\\|$", xlim=(0, 40))
    for ax, t, xl, yl in [(axes[1], "Is direction $l$ strong in both $W_e$ and $W_r$?", "$\\|w_{e,l}\\|$", "$\\|w_{r,l}\\|$"),
                          (axes[2], "Which score does the output read? (per $l$)", "$\\|c_{e,l}\\|$ (reads $e_l$)",
                           "$\\|c_{r,l}\\|$ (reads $r_l$)")]:
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], color=GREY, lw=1, ls="--")
        ax.set(title=t, xlabel=xl, ylabel=yl, xlim=(0, lim), ylim=(0, lim))
    for ax in axes:
        legend(ax, fontsize=10.5)
    save(fig, out, "We_Wr_dominant.png")


def fig_readout(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for name, label, c, ls in PRIMAL:
        ep, ce = dirs_matrix(data[name]["dirs"], "cw_e_norm")
        ep, cr = dirs_matrix(data[name]["dirs"], "cw_r_norm")
        ce, cr = ce[:, 0], cr[:, 0]           # concate_weight is shared by the heads
        axes[0].plot(ep + 1, ce.mean(1), color=c, ls=ls, label=label + ": reads $e$")
        axes[0].plot(ep + 1, cr.mean(1), color=c, ls=":", label=label + ": reads $r$")
        ep, we = dirs_matrix(data[name]["dirs"], "we_col_norm")
        ep, wr = dirs_matrix(data[name]["dirs"], "wr_col_norm")
        ge, gr = (we.mean(1) * ce), (wr.mean(1) * cr)
        axes[1].plot(ep + 1, ge.sum(1) / (ge.sum(1) + gr.sum(1)), color=c, ls=ls, label=label)
        we, wr, cef, crf = final_dirs(data, name)
        axes[2].scatter(we, cef, s=16, color=c, marker="o", alpha=0.8,
                        label="{}: $e$, r = {:.2f}".format(label, np.corrcoef(we, cef)[0, 1]))
        axes[2].scatter(wr, crf, s=16, color=c, marker="^", alpha=0.5, facecolors="none",
                        label="{}: $r$, r = {:.2f}".format(label, np.corrcoef(wr, crf)[0, 1]))
    axes[0].set(title="Output weights $\\|c_{e,l}\\|$, $\\|c_{r,l}\\|$, mean over $l$", xlabel="Epoch")
    axes[1].axhline(0.5, color=GREY, lw=1, ls="--")
    axes[1].set(title="Share of the output path through $e$", xlabel="Epoch", ylim=(0.3, 0.7))
    axes[1].text(0.03, 0.05, "$\\sum_l \\|w_{e,l}\\|\\,\\|c_{e,l}\\|$ / ($e$ + $r$ terms)", transform=axes[1].transAxes,
                 fontsize=11.5, color=GREY)
    axes[2].set(title="Strong columns are the ones the output reads", xlabel="$\\|w_{\\cdot,l}\\|$ (last epoch)",
                ylabel="$\\|c_{\\cdot,l}\\|$")
    for ax in axes:
        legend(ax, fontsize=10.5)
    save(fig, out, "readout.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in1k", default=os.path.join(HERE, "results"))
    p.add_argument("--in100", default=os.path.join(HERE, "..", "imagenet100_eta_ablation", "results", "raw_logs"))
    p.add_argument("--out", default=os.path.join(HERE, "results", "figures"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = {}
    for name, *_ in RUNS:
        d = os.path.join(a.in1k, name)
        data[name] = {"log": load_log(d)}
        if name.startswith("primal"):
            dirs = os.path.join(d, "W_dirs.csv.gz")
            data[name].update(J=load_csv(os.path.join(d, "J_log.csv")), W=load_csv(os.path.join(d, "W_log.csv")),
                              dirs=load_csv(dirs if os.path.exists(dirs) else dirs[:-3]))
    fig_accuracy(data, a.out)
    fig_j(data, a.out)
    fig_lambda(data, a.out)
    fig_lambda_wd(data, a.in100, a.out)
    fig_lambda_heatmap(data, a.out)
    fig_w_norms(data, a.out)
    fig_coupling(data, a.out)
    fig_columns(data, a.out)
    fig_dominant(data, a.out)
    fig_readout(data, a.out)


if __name__ == "__main__":
    main()
