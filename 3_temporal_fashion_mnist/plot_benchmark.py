#!/usr/bin/env python3
"""
plot_benchmark.py – plot Accuracy and Coverage (@75%) only for FashionMNIST
temporal benchmark results (Gaussian noise std from benchmark_run.py).

Styling matches benchmark_summary.py (colors, markers, legend, layout).

Usage
-----
    python plot_benchmark.py
    python plot_benchmark.py --in-dir benchmark
    python plot_benchmark.py --methods nn gbf kalman
    python plot_benchmark.py --out-prefix figures/acc_cov_fashionmnist
"""

import argparse
import os
import time

import numpy as np

from benchmark_summary import METRIC_LABELS, METHOD_ORDER, build_summary, load_all

PLOT_METRICS = ["accuracy", "coverage_75"]

PLOT_YLABELS = {
    "accuracy":    METRIC_LABELS["accuracy"],
    "coverage_75": "Coverage probability",
}

X_LABEL = "Gaussian Noise Level"

NOISE_MIN = 0.0
NOISE_MAX = 0.5

# Legend order (colors/markers stay tied to METHOD_ORDER from benchmark_summary)
LEGEND_METHOD_ORDER = [
    "gbf", "cvae", "kalman", "scale", "deepbayes", "hmmnn", "nn",
]

# Display names in figure legend (keys = CSV method column)
METHOD_DISPLAY_NAMES = {
    "gbf":       "GBF",
    "cvae":      "CVAE",
    "kalman":    "KALMAN",
    "scale":     "SCALE",
    "deepbayes": "DEEPBAYES",
    "hmmnn":     "HMMNN",
    "nn":        "NN",
}

_METHOD_STYLE_SLOT = {m: i for i, m in enumerate(METHOD_ORDER)}
_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def style_maps_for_methods(method_names: list, prop_cycle: list) -> tuple:
    unknown = sorted(set(method_names) - set(_METHOD_STYLE_SLOT))
    unk_slot = {m: len(METHOD_ORDER) + j for j, m in enumerate(unknown)}
    ncy = len(prop_cycle)
    colors, marker_map = {}, {}
    for name in method_names:
        slot = _METHOD_STYLE_SLOT[name] if name in _METHOD_STYLE_SLOT else unk_slot[name]
        colors[name] = prop_cycle[slot % ncy]
        marker_map[name] = _MARKERS[slot % len(_MARKERS)]
    return colors, marker_map


def order_for_legend(names: list) -> list:
    have = set(names)
    ordered = [m for m in LEGEND_METHOD_ORDER if m in have]
    rest = sorted(m for m in names if m not in ordered)
    return ordered + rest


def display_name(method: str) -> str:
    return METHOD_DISPLAY_NAMES.get(method, method.upper())


def plot_acc_cov(summary_rows, method_names, noise_levels, save_path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {name: {m: ([], []) for m in PLOT_METRICS} for name in method_names}
    for row in summary_rows:
        name = row["method"]
        if name not in data:
            continue
        for m in PLOT_METRICS:
            data[name][m][0].append(row[f"{m}_mean"])
            data[name][m][1].append(row[f"{m}_std"])

    prop_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors, marker_map = style_maps_for_methods(method_names, prop_cycle)
    x = np.array(noise_levels)

    fig, axes = plt.subplots(1, len(PLOT_METRICS),
                             figsize=(5 * len(PLOT_METRICS), 4.5))
    if len(PLOT_METRICS) == 1:
        axes = [axes]

    for ax, metric in zip(axes, PLOT_METRICS):
        for name in method_names:
            means = np.array(data[name][metric][0])
            stds = np.array(data[name][metric][1])
            if np.all(np.isnan(means)):
                continue
            ax.plot(x, means, marker=marker_map[name], label=display_name(name),
                    color=colors[name], linewidth=2)
            ax.fill_between(x, means - stds, means + stds,
                            alpha=0.2, color=colors[name])

        ax.set_xlabel(X_LABEL, fontsize=11)
        ax.set_ylabel(PLOT_YLABELS[metric], fontsize=11)
        ax.set_xticks(x)
        ax.grid(True, linestyle="--", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               ncol=min(len(method_names), 7),
               fontsize=10, frameon=True,
               bbox_to_anchor=(0.5, 1))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved → {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot accuracy + coverage with benchmark_summary styling")
    parser.add_argument("--in-dir", type=str, default="benchmark",
                        help="Folder containing per-method CSV files")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="Only these methods (default: all valid CSVs)")
    parser.add_argument("--out-dir", type=str, default="figures",
                        help="Output directory for figures (default: figures/)")
    parser.add_argument("--out-prefix", type=str, default=None,
                        help="Output path prefix without extension "
                             "(default: <out-dir>/acc_cov_<timestamp>)")
    args = parser.parse_args()

    if not os.path.isdir(args.in_dir):
        print(f"Error: directory not found: {args.in_dir}")
        raise SystemExit(1)

    selected = set(args.methods) if args.methods else set()
    all_rows, method_names, noise_levels = load_all(args.in_dir, selected)

    if not all_rows:
        print("No usable data rows after loading.")
        raise SystemExit(1)

    summary_rows = build_summary(all_rows, method_names, noise_levels)

    noise_levels = [n for n in noise_levels if NOISE_MIN <= n <= NOISE_MAX]
    summary_rows = [r for r in summary_rows
                    if NOISE_MIN <= r["noise_std"] <= NOISE_MAX]

    if not noise_levels:
        print(f"No data in noise range [{NOISE_MIN}, {NOISE_MAX}].")
        raise SystemExit(1)

    legend_order = order_for_legend(method_names)

    ts = time.strftime("%Y%m%d_%H%M%S")
    prefix = args.out_prefix or os.path.join(args.out_dir, f"acc_cov_{ts}")
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)

    plot_acc_cov(summary_rows, legend_order, noise_levels, f"{prefix}.png")
    plot_acc_cov(summary_rows, legend_order, noise_levels, f"{prefix}.pdf")


if __name__ == "__main__":
    main()
