#!/usr/bin/env python3
"""
benchmark_summary.py – summarise per-method CSV files from benchmark_run.py.

Reads  benchmark/<method>.csv  (columns: method, noise_amplitude, run, seed,
sample_ids, accuracy, precision, recall, f1, auc, coverage_75, brier, ece),
writes  benchmark/summary_<timestamp>.csv  and optional comparison figures.

Legacy CSVs with column name ``flip_ratio`` or without the new classification
metrics are still accepted; missing precision/recall/f1/auc are treated as NaN.

Usage
-----
    python benchmark_summary.py
    python benchmark_summary.py --in-dir benchmark
    python benchmark_summary.py --methods nn cvae gbf kalman
    python benchmark_summary.py --no-plot
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np

CLASSIFICATION_METRICS = ["accuracy", "precision", "recall", "f1", "auc"]
CALIBRATION_METRICS = ["coverage_75", "brier", "ece"]
METRICS = CLASSIFICATION_METRICS + CALIBRATION_METRICS

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "auc": "AUC",
    "coverage_75": "Coverage (@75%)",
    "brier": "Brier Score",
    "ece": "ECE",
}

METHOD_ORDER = ["nn", "cvae", "scale", "deepbayes", "gbf", "hmmnn", "kalman"]

SKIP_CSV_PREFIXES = ("summary_", "benchmark_")

CORE_METRICS = {"accuracy", "coverage_75", "brier", "ece"}


def discover_method_csvs(in_dir: str) -> list[tuple[str, str]]:
    """Return [(method_name, path), ...] for per-method result CSVs."""
    found = []
    for fname in sorted(os.listdir(in_dir)):
        if not fname.endswith(".csv"):
            continue
        base = fname[:-4]
        if any(base.startswith(p) for p in SKIP_CSV_PREFIXES):
            continue
        found.append((base, os.path.join(in_dir, fname)))
    return found


def sort_method_entries(entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
    rank = {n: i for i, n in enumerate(METHOD_ORDER)}

    def key(item: tuple[str, str]) -> tuple[int, str]:
        name = item[0]
        return (rank.get(name, len(METHOD_ORDER)), name)

    return sorted(entries, key=key)


def _noise_key(fieldnames: list[str] | None) -> str | None:
    if not fieldnames:
        return None
    if "noise_amplitude" in fieldnames:
        return "noise_amplitude"
    if "flip_ratio" in fieldnames:
        return "flip_ratio"
    return None


def load_method_csv(path: str) -> list[dict]:
    rows: list[dict] = []
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            nk = _noise_key(reader.fieldnames)
            if nk is None or reader.fieldnames is None:
                return []
            need = {"method", nk, "run", *CORE_METRICS}
            if not need.issubset(set(reader.fieldnames)):
                return []
            for row in reader:
                row_metrics = {m: float(row[m]) for m in METRICS if m in row and row[m] != ""}
                if not CORE_METRICS.issubset(row_metrics):
                    continue
                rows.append(
                    {
                        "method": row["method"],
                        "noise_amplitude": float(row[nk]),
                        "run": int(row["run"]),
                        "seed": row.get("seed", ""),
                        "sample_ids": row.get("sample_ids", ""),
                        **{m: row_metrics.get(m, float("nan")) for m in METRICS},
                    }
                )
    except (ValueError, KeyError, OSError):
        return []
    return rows


def load_all(
    in_dir: str,
    selected: set[str],
) -> tuple[list[dict], list[str], list[float]]:
    all_rows: list[dict] = []
    found_names: list[str] = []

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
        missing_new = sum(
            1 for r in rows if any(np.isnan(r[m]) for m in CLASSIFICATION_METRICS[1:])
        )
        note = f"  ({missing_new} rows missing precision/recall/f1/auc)" if missing_new else ""
        print(f"  Loaded {len(rows):>4} rows  ← {path}{note}")

    noise_levels = sorted({r["noise_amplitude"] for r in all_rows})
    return all_rows, found_names, noise_levels


def build_summary(
    all_rows: list[dict],
    method_names: list[str],
    noise_levels: list[float],
) -> list[dict]:
    grouped: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for row in all_rows:
        grouped[(row["method"], row["noise_amplitude"])].append(row)

    summary_rows: list[dict] = []
    for name in method_names:
        for noise in noise_levels:
            runs = grouped.get((name, noise), [])
            entry: dict = {
                "method": name,
                "noise_amplitude": noise,
                "n_runs": len(runs),
            }
            for m in METRICS:
                vals = np.array([r[m] for r in runs], dtype=np.float64)
                if vals.size == 0:
                    entry[f"{m}_mean"] = float("nan")
                    entry[f"{m}_std"] = float("nan")
                else:
                    entry[f"{m}_mean"] = float(np.nanmean(vals))
                    entry[f"{m}_std"] = float(np.nanstd(vals))
            summary_rows.append(entry)
    return summary_rows


def save_summary_csv(summary_rows: list[dict], path: str) -> None:
    fields = ["method", "noise_amplitude", "n_runs"] + [
        f"{m}_{s}" for m in METRICS for s in ("mean", "std")
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)


def _print_metric_table(
    summary_rows: list[dict],
    metrics: list[str],
    title: str,
    col_w: int = 13,
) -> None:
    header = (
        f"{'Method':<12} {'Noise':>6}  {'n':>2} | "
        + "  ".join(f"{METRIC_LABELS[m]:>{col_w}}" for m in metrics)
    )
    width = max(len(header), 72)
    print(f"\n{'=' * width}")
    print(title)
    print(f"{'=' * width}")
    print(header)
    print("-" * width)

    def fmt(row: dict, m: str) -> str:
        mn = row[f"{m}_mean"]
        std = row[f"{m}_std"]
        if mn != mn:
            return f"{'N/A':>{col_w}}"
        return f"{mn:.4f}±{std:.4f}"

    prev_method: str | None = None
    for row in summary_rows:
        if prev_method and row["method"] != prev_method:
            print()
        prev_method = row["method"]
        print(
            f"{row['method']:<12} {row['noise_amplitude']:>6.2f}  {row['n_runs']:>2} | "
            + "  ".join(fmt(row, m) for m in metrics)
        )


def print_summary_table(summary_rows: list[dict]) -> None:
    _print_metric_table(
        summary_rows,
        CLASSIFICATION_METRICS,
        "CLASSIFICATION METRICS  (mean ± std across runs)",
    )
    _print_metric_table(
        summary_rows,
        CALIBRATION_METRICS,
        "CALIBRATION METRICS  (mean ± std across runs)",
    )


def _plot_metric_grid(
    summary_rows: list[dict],
    method_names: list[str],
    noise_levels: list[float],
    metrics: list[str],
    save_path: str,
    ncols: int,
    suptitle: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {name: {m: ([], []) for m in metrics} for name in method_names}
    for row in summary_rows:
        name = row["method"]
        if name not in data:
            continue
        for m in metrics:
            data[name][m][0].append(row[f"{m}_mean"])
            data[name][m][1].append(row[f"{m}_std"])

    prop_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {name: prop_cycle[i % len(prop_cycle)] for i, name in enumerate(method_names)}
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    marker_map = {name: markers[i % len(markers)] for i, name in enumerate(method_names)}
    x = np.array(noise_levels)

    n_metrics = len(metrics)
    nrows = (n_metrics + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.0 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, metric in zip(axes, metrics):
        for name in method_names:
            means = np.array(data[name][metric][0])
            stds = np.array(data[name][metric][1])
            if np.all(np.isnan(means)):
                continue
            ax.plot(
                x,
                means,
                marker=marker_map[name],
                label=name,
                color=colors[name],
                linewidth=2,
            )
            ax.fill_between(x, means - stds, means + stds, alpha=0.2, color=colors[name])

        ax.set_xlabel("Gaussian noise amplitude", fontsize=10)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=10)
        ax.set_title(METRIC_LABELS[metric], fontsize=11)
        ax.set_xticks(x)
        ax.grid(True, linestyle="--", alpha=0.5)

    for ax in axes[n_metrics:]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=min(len(method_names), 7),
            fontsize=9,
            frameon=True,
            bbox_to_anchor=(0.5, 1.02),
        )

    fig.suptitle(suptitle, fontsize=13, y=1.06)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved      → {save_path}")


def plot_summary(
    summary_rows: list[dict],
    method_names: list[str],
    noise_levels: list[float],
    save_path_prefix: str,
) -> None:
    cls_path = f"{save_path_prefix}_classification.png"
    cal_path = f"{save_path_prefix}_calibration.png"
    all_path = f"{save_path_prefix}_all.png"

    _plot_metric_grid(
        summary_rows,
        method_names,
        noise_levels,
        CLASSIFICATION_METRICS,
        cls_path,
        ncols=3,
        suptitle="Classification metrics vs noise",
    )
    _plot_metric_grid(
        summary_rows,
        method_names,
        noise_levels,
        CALIBRATION_METRICS,
        cal_path,
        ncols=3,
        suptitle="Calibration metrics vs noise",
    )
    _plot_metric_grid(
        summary_rows,
        method_names,
        noise_levels,
        METRICS,
        all_path,
        ncols=4,
        suptitle="All benchmark metrics vs noise",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarise benchmark_run.py LPBF results and generate plots",
    )
    parser.add_argument(
        "--in-dir",
        type=str,
        default="benchmark",
        help="Folder containing per-method CSV files",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Only these methods (default: every valid CSV in the folder)",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip figure generation")
    args = parser.parse_args()

    if not os.path.isdir(args.in_dir):
        print(f"Error: directory not found: {args.in_dir}")
        raise SystemExit(1)

    selected = set(args.methods) if args.methods else set()

    print(
        f"Loading CSVs from {args.in_dir}/"
        + (
            f" (methods: {', '.join(sorted(selected))})"
            if selected
            else " — all method CSVs found"
        )
    )
    all_rows, method_names, noise_levels = load_all(args.in_dir, selected)

    if not all_rows:
        print("\nNo usable data rows after loading.")
        print("Run: python benchmark_run.py --methods nn --n-runs 1 --noise 0")
        raise SystemExit(1)

    print(f"\nMethods found : {method_names}")
    print(f"Noise levels  : {noise_levels}")
    print(f"Total rows    : {len(all_rows)}")

    summary_rows = build_summary(all_rows, method_names, noise_levels)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(args.in_dir, f"summary_{timestamp}.csv")
    save_summary_csv(summary_rows, summary_path)
    print(f"\nSummary CSV   → {summary_path}")

    print_summary_table(summary_rows)

    if not args.no_plot:
        plot_prefix = os.path.join(args.in_dir, f"summary_{timestamp}")
        plot_summary(summary_rows, method_names, noise_levels, plot_prefix)


if __name__ == "__main__":
    main()
