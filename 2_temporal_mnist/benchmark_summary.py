#!/usr/bin/env python3
"""
benchmark_summary.py – read per-method CSV files produced by benchmark_run.py,
generate a summary table (mean ± std) and a four-panel figure.

By default, every method that has a readable `<name>.csv` in the folder is included
(summary / aggregate CSVs written by this script are skipped).

Usage
-----
    python benchmark_summary.py                  # all method CSVs under benchmark/
    python benchmark_summary.py --in-dir mydir   # custom folder
    python benchmark_summary.py --methods nn gbf kalman  # subset only
"""

import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np

METRICS = ["accuracy", "coverage_75", "brier", "ece"]

METRIC_LABELS = {
    "accuracy":    "Accuracy",
    "coverage_75": "Coverage (@75%)",
    "brier":       "Brier Score",
    "ece":         "ECE",
}

# Preferred display order (scripts not in this list are appended alphabetically)
# Preferred plot/table order among files actually present on disk.
METHOD_ORDER = ["nn", "cvae", "scale", "deepbayes", "gbf", "hmmnn", "kalman"]

# CSV filenames produced by this script or legacy monolithic benchmark — not per-method runs.
SKIP_CSV_PREFIXES = ("summary_", "benchmark_")


def discover_method_csvs(in_dir: str) -> list:
    """
    Return [(method_name, path), ...] for candidate per-method result files.
    Excludes summary_*.csv / benchmark_*.csv in the same folder.
    """
    found = []
    for fname in sorted(os.listdir(in_dir)):
        if not fname.endswith(".csv"):
            continue
        base = fname[:-4]
        if any(base.startswith(p) for p in SKIP_CSV_PREFIXES):
            continue
        found.append((base, os.path.join(in_dir, fname)))
    return found


def sort_method_entries(entries: list) -> list:
    """METHOD_ORDER first, then any other names alphabetically."""
    rank = {n: i for i, n in enumerate(METHOD_ORDER)}

    def key(item):
        name = item[0]
        return (rank.get(name, len(METHOD_ORDER)), name)

    return sorted(entries, key=key)


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_method_csv(path: str) -> list:
    """Return list of row dicts from a method CSV file."""
    rows = []
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            need = {"method", "flip_ratio", "run", *METRICS}
            if reader.fieldnames is None or not need.issubset(set(reader.fieldnames)):
                return []
            for row in reader:
                rows.append({
                    "method":     row["method"],
                    "flip_ratio": float(row["flip_ratio"]),
                    "run":        int(row["run"]),
                    **{m: float(row[m]) for m in METRICS},
                })
    except (ValueError, KeyError, OSError):
        return []
    return rows


def load_all(in_dir: str, selected: set) -> tuple:
    """
    Load every per-method CSV discovered under in_dir (unless --methods filters).

    Returns (rows, method_names, noise_levels).
    """
    all_rows    = []
    found_names = []

    candidates = sort_method_entries(discover_method_csvs(in_dir))

    for name, path in candidates:
        if selected and name not in selected:
            continue
        rows = load_method_csv(path)
        if not rows:
            try:
                with open(path, newline="") as f:
                    n_lines = sum(1 for _ in f)
                if n_lines <= 1:
                    print(f"  Skip (no data rows, only header?)  ← {path}")
                else:
                    print(f"  Skip (wrong CSV schema or parse error?) ← {path}")
            except OSError:
                print(f"  Skip (unreadable)                    ← {path}")
            continue
        all_rows.extend(rows)
        found_names.append(name)
        print(f"  Loaded {len(rows):>4} rows  ← {path}")

    noise_levels = sorted({r["flip_ratio"] for r in all_rows})
    return all_rows, found_names, noise_levels


# ─────────────────────────────────────────────────────────────────────────────
# Summary computation
# ─────────────────────────────────────────────────────────────────────────────

def build_summary(all_rows: list, method_names: list,
                  noise_levels: list) -> list:
    grouped = defaultdict(list)
    for row in all_rows:
        grouped[(row["method"], row["flip_ratio"])].append(row)

    summary_rows = []
    for name in method_names:
        for flip in noise_levels:
            runs  = grouped.get((name, flip), [])
            entry = {"method": name, "flip_ratio": flip, "n_runs": len(runs)}
            for m in METRICS:
                vals = [r[m] for r in runs]
                if vals:
                    entry[f"{m}_mean"] = np.mean(vals)
                    entry[f"{m}_std"]  = np.std(vals)
                else:
                    entry[f"{m}_mean"] = float("nan")
                    entry[f"{m}_std"]  = float("nan")
            summary_rows.append(entry)
    return summary_rows


# ─────────────────────────────────────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────────────────────────────────────

def save_summary_csv(summary_rows: list, path: str):
    fields = ["method", "flip_ratio", "n_runs"] + [
        f"{m}_{s}" for m in METRICS for s in ("mean", "std")
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)


def print_summary_table(summary_rows: list):
    col_w = 13

    def fmt(row, m):
        mn  = row[f"{m}_mean"]
        std = row[f"{m}_std"]
        if mn != mn:
            return f"{'N/A':>{col_w}}"
        return f"{mn:.4f}±{std:.4f}"

    print(f"\n{'='*105}")
    print("SUMMARY  (mean ± std across runs)")
    print(f"{'='*105}")
    print(f"{'Method':<12} {'Noise':>6}  {'n':>2} | "
          + "  ".join(f"{METRIC_LABELS[m]:>{col_w}}" for m in METRICS))
    print("-" * 105)

    prev_method = None
    for row in summary_rows:
        if prev_method and row["method"] != prev_method:
            print()
        prev_method = row["method"]
        print(f"{row['method']:<12} {row['flip_ratio']:>6.2f}  {row['n_runs']:>2} | "
              + "  ".join(fmt(row, m) for m in METRICS))


def plot_summary(summary_rows: list, method_names: list,
                 noise_levels: list, save_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Build data[method][metric] = (means, stds)
    data = {name: {m: ([], []) for m in METRICS} for name in method_names}
    for row in summary_rows:
        name = row["method"]
        if name not in data:
            continue
        for m in METRICS:
            data[name][m][0].append(row[f"{m}_mean"])
            data[name][m][1].append(row[f"{m}_std"])

    prop_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors     = {name: prop_cycle[i % len(prop_cycle)]
                  for i, name in enumerate(method_names)}
    markers    = ["o", "s", "^", "D", "v", "P", "X"]
    marker_map = {name: markers[i % len(markers)]
                  for i, name in enumerate(method_names)}
    x = np.array(noise_levels)

    fig, axes = plt.subplots(1, len(METRICS),
                             figsize=(5 * len(METRICS), 4.5))
    if len(METRICS) == 1:
        axes = [axes]

    for ax, metric in zip(axes, METRICS):
        for name in method_names:
            means = np.array(data[name][metric][0])
            stds  = np.array(data[name][metric][1])
            if np.all(np.isnan(means)):
                continue
            ax.plot(x, means, marker=marker_map[name], label=name,
                    color=colors[name], linewidth=2)
            ax.fill_between(x, means - stds, means + stds,
                            alpha=0.2, color=colors[name])

        ax.set_xlabel("Pixel Flip Probability", fontsize=11)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=11)
        ax.set_title(METRIC_LABELS[metric], fontsize=12)
        ax.set_xticks(x)
        ax.grid(True, linestyle="--", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               ncol=min(len(method_names), 7),
               fontsize=10, frameon=True,
               bbox_to_anchor=(0.5, 1.02))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved      → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Summarise benchmark_run.py results and generate plots")
    parser.add_argument("--in-dir",  type=str, default="benchmark",
                        help="Folder containing per-method CSV files")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="Only these methods (default: every valid CSV in the folder)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip figure generation")
    args = parser.parse_args()

    if not os.path.isdir(args.in_dir):
        print(f"Error: directory not found: {args.in_dir}")
        raise SystemExit(1)

    selected = set(args.methods) if args.methods else set()

    print(f"Loading CSVs from {args.in_dir}/"
          f"{' (methods: ' + ', '.join(sorted(selected)) + ')' if selected else ' — all method CSVs found'}")
    all_rows, method_names, noise_levels = load_all(args.in_dir, selected)

    if not all_rows:
        print("\nNo usable data rows after loading.")
        print("If CSV files only contain a header, re-run benchmark_run.py after pulling the latest fix.")
        raise SystemExit(1)

    print(f"\nMethods found : {method_names}")
    print(f"Noise levels  : {noise_levels}")
    total_rows = len(all_rows)
    print(f"Total rows    : {total_rows}")

    summary_rows = build_summary(all_rows, method_names, noise_levels)

    timestamp    = time.strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(args.in_dir, f"summary_{timestamp}.csv")
    save_summary_csv(summary_rows, summary_path)
    print(f"\nSummary CSV   → {summary_path}")

    print_summary_table(summary_rows)

    if not args.no_plot:
        plot_path = os.path.join(args.in_dir, f"summary_{timestamp}.png")
        plot_summary(summary_rows, method_names, noise_levels, plot_path)


if __name__ == "__main__":
    main()
