"""
plot_posterior.py — overlay CVAE and CNN predictions on a single figure.

Pre-requisites (run in this order before plot_posterior.py):
    python cvae_classifier.py   # writes figure/label_prediction_softmax_stats.npz
    python cnn_classifier.py    # writes figure/label_cnn_prediction_softmax.npz

Usage:
    python plot_posterior.py [--no-plot]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

from cvae_classifier import (
    FIG_DIR,
    LINE_CLASS_COLOR,
    MU0, MU1, SIG0, SIG1, RANGE_X_REF,
    analytic_posterior_grid,
)

SCRIPT_DIR = Path(__file__).resolve().parent

# ── per-class styling ──────────────────────────────────────────────────────────
# class-0: green family  |  class-1: blue family
CVAE_STYLE = (
    dict(face="#7CB342", edge="#33691E", err="#689F38"),   # c0
    dict(face="#42A5F5", edge="#0D47A1", err="#1976D2"),   # c1
)
# CNN 与解析真值同色，靠线型 (-.) 区分


def load_cvae(path: Path):
    d = np.load(path)
    return d["xs"], d["mean_c"], d["var_c"]


def load_cnn(path: Path):
    d = np.load(path)
    prob_cnn = d["prob_cnn"]
    var_c = d["var_c"] if "var_c" in d else np.zeros_like(prob_cnn)
    return d["xs"], prob_cnn, var_c


def analytic_at(xs: np.ndarray) -> np.ndarray:
    """Return analytic posterior P(y=k|x) evaluated at each point in xs. Shape (n, 2)."""
    d0 = np.exp(-0.5 * ((xs - MU0) / SIG0) ** 2) / (SIG0 * np.sqrt(2 * np.pi))
    d1 = np.exp(-0.5 * ((xs - MU1) / SIG1) ** 2) / (SIG1 * np.sqrt(2 * np.pi))
    s  = d0 + d1
    return np.stack([d0 / s, d1 / s], axis=1)   # (n, 2)


def compute_mse(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean squared error across all points and classes."""
    return float(np.mean((pred - truth) ** 2))


def print_errors(
    xs_cvae: np.ndarray, mean_c: np.ndarray,
    xs_cnn:  np.ndarray, prob_cnn: np.ndarray,
) -> None:
    ref_cvae = analytic_at(xs_cvae)   # (n_cvae, 2)
    ref_cnn  = analytic_at(xs_cnn)    # (n_cnn,  2)

    mse_cvae = compute_mse(mean_c,  ref_cvae)
    mse_cnn  = compute_mse(prob_cnn, ref_cnn)

    class_size = mean_c.shape[1]

    print("\n── MSE vs analytic posterior ──────────────────────────────")
    print(f"  CVAE  overall MSE : {mse_cvae:.6f}")
    for k in range(class_size):
        print(f"    class {k}: {compute_mse(mean_c[:, k:k+1], ref_cvae[:, k:k+1]):.6f}")
    print(f"  CNN   overall MSE : {mse_cnn:.6f}")
    for k in range(class_size):
        print(f"    class {k}: {compute_mse(prob_cnn[:, k:k+1], ref_cnn[:, k:k+1]):.6f}")
    print("───────────────────────────────────────────────────────────\n")

    return mse_cvae, mse_cnn


def plot_compare(
    xs_cvae: np.ndarray, mean_c: np.ndarray, var_c: np.ndarray,
    xs_cnn:  np.ndarray, prob_cnn: np.ndarray, var_cnn: np.ndarray,
    mse_cvae: float, mse_cnn: float,
    out_png: Path, out_pdf: Path,
) -> None:
    xg, p0, p1 = analytic_posterior_grid(MU0, SIG0, MU1, SIG1, RANGE_X_REF)

    class_size = mean_c.shape[1]
    yerr = np.sqrt(np.clip(var_c, 0.0, None))
    yerr_cnn = np.sqrt(np.clip(var_cnn, 0.0, None))

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    # ── ground truth: thick solid lines ─────────────────────────────────────
    ax.plot(xg, p0, color=LINE_CLASS_COLOR[0], lw=2.8, linestyle="-")
    ax.plot(xg, p1, color=LINE_CLASS_COLOR[1], lw=2.8, linestyle="-")

    ax.grid(axis="both", linestyle="--", linewidth=0.7, alpha=0.42)
    ax.set_axisbelow(True)

    # ── CVAE predictions (mean line + shaded band) ───────────────────────────
    legend_handles: list = []
    legend_labels: list = []
    for k in range(class_size):
        st = CVAE_STYLE[k % len(CVAE_STYLE)]
        lo = np.clip(mean_c[:, k] - yerr[:, k], 0.0, 1.0)
        hi = np.clip(mean_c[:, k] + yerr[:, k], 0.0, 1.0)
        ax.fill_between(xs_cvae, lo, hi, color=st["face"], alpha=0.35, zorder=2)
        ax.plot(xs_cvae, mean_c[:, k], color=st["edge"], lw=2.0, linestyle="--", zorder=3)
        legend_handles.append(
            mlines.Line2D([], [], color=st["edge"], lw=2.0, linestyle="--")
        )
        legend_labels.append(rf"$P_{{\mathrm{{CVAE}}}}(y={k}\mid x)$")

    # ── CNN predictions (mean line + shaded band across seeds) ───────────────
    for k in range(class_size):
        color = LINE_CLASS_COLOR[k % len(LINE_CLASS_COLOR)]
        lo = np.clip(prob_cnn[:, k] - yerr_cnn[:, k], 0.0, 1.0)
        hi = np.clip(prob_cnn[:, k] + yerr_cnn[:, k], 0.0, 1.0)
        ax.fill_between(xs_cnn, lo, hi, color=color, alpha=0.2, zorder=4)
        ax.plot(
            xs_cnn, prob_cnn[:, k],
            color=color, lw=2.2, linestyle=":", zorder=5,
        )
        legend_handles.append(
            mlines.Line2D([], [], color=color, lw=2.2, linestyle=":")
        )
        legend_labels.append(rf"$P_{{\mathrm{{NN}}}}(y={k}\mid x)$")

    for k in range(class_size):
        legend_handles.insert(
            k,
            mlines.Line2D([], [], color=LINE_CLASS_COLOR[k], lw=2.8, linestyle="-"),
        )
        legend_labels.insert(k, rf"$P_{{\mathrm{{TRUE}}}}(y={k}\mid x)$")

    ax.set_xlabel("x", fontsize=16)
    ax.set_ylabel(r"Posterior probability $P(y|x)$", fontsize=16)
    ax.tick_params(axis="both", labelsize=16)
    ax.set_ylim(-0.05, 1.05)

    ax.legend(
        legend_handles, legend_labels,
        loc="best", framealpha=0.95, fontsize=12,
        handlelength=3.0, handletextpad=0.9, borderpad=0.8,
    )

    fig.tight_layout()
    fig.savefig(out_pdf, transparent=True)
    fig.savefig(out_png, dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")


def main():
    parser = argparse.ArgumentParser(description="Overlay CVAE and CNN predictions.")
    parser.add_argument(
        "--cvae-npz",
        type=Path,
        default=FIG_DIR / "label_prediction_softmax_stats.npz",
        help="NPZ file produced by cvae_classifier.py",
    )
    parser.add_argument(
        "--cnn-npz",
        type=Path,
        default=FIG_DIR / "label_cnn_prediction_softmax.npz",
        help="NPZ file produced by cnn_classifier.py",
    )
    parser.add_argument("--out-png", type=Path, default=FIG_DIR / "compare_cvae_cnn.png")
    parser.add_argument("--out-pdf", type=Path, default=FIG_DIR / "compare_cvae_cnn.pdf")
    parser.add_argument("--no-plot", action="store_true", help="Dry-run: skip figure saving")
    args = parser.parse_args()

    if not args.cvae_npz.is_file():
        raise FileNotFoundError(
            f"CVAE result not found: {args.cvae_npz}\n"
            "Run: python cvae_classifier.py"
        )
    if not args.cnn_npz.is_file():
        raise FileNotFoundError(
            f"CNN result not found: {args.cnn_npz}\n"
            "Run: python cnn_classifier.py"
        )

    xs_cvae, mean_c, var_c = load_cvae(args.cvae_npz)
    xs_cnn,  prob_cnn, var_cnn = load_cnn(args.cnn_npz)

    print(f"CVAE: {len(xs_cvae)} x-points, {mean_c.shape[1]} classes")
    print(f"CNN : {len(xs_cnn)}  x-points, {prob_cnn.shape[1]} classes")

    mse_cvae, mse_cnn = print_errors(xs_cvae, mean_c, xs_cnn, prob_cnn)

    if not args.no_plot:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plot_compare(xs_cvae, mean_c, var_c, xs_cnn, prob_cnn, var_cnn,
                     mse_cvae, mse_cnn, args.out_png, args.out_pdf)


if __name__ == "__main__":
    main()
