#!/usr/bin/env python3
"""
benchmark_run.py – run selected classifiers across Gaussian noise levels and
save per-method result CSV files.

Each method's results are appended to  benchmark/<method>.csv
so you can re-run a single method without losing other methods' data.

Usage
-----
    # Run all methods (default noise levels, 5 runs each)
    nohup python -u benchmark_run.py > benchmark_run.log 2>&1 &

    # Train all models first, then run benchmark
    python benchmark_run.py --train

    # Run only nn and hmmnn
    python benchmark_run.py --methods nn hmmnn

    # Custom noise levels and run count
    python benchmark_run.py --noise 0 0.1 0.2 --n-runs 3

    # Quick smoke-test
    python benchmark_run.py --methods nn --n-runs 1 --noise 0
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_NOISE  = [
    0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50,
]
DEFAULT_NRUNS  = 5
DEFAULT_OUTDIR = "benchmark"
METRICS        = ["accuracy", "macro_f1", "coverage_75", "brier", "ece"]

# (name, base_command, block_index)
# block_index: which occurrence of the metrics block in stdout to use (0-based).
# All methods use their script-default model paths / hyperparameters.
#
# scale: to use the best model from the hyperparameter search, override with:
#   [sys.executable, "scale_classifier.py",
#    "--model", "models/scale_l32_h256_bt1.0_lr1e3.pt",
#    "--latent", "32", "--dim-h", "256", "--beta", "1.0"]
ALL_METHODS = [
    ("nn",          [sys.executable, "method/nn_classifier.py"],          0),
    ("hmmnn",       [sys.executable, "method/hmmnn_classifier.py"],       0),
    ("cvae",        [sys.executable, "method/cvae_classifier.py"],        0),
    ("scale",       [sys.executable, "method/scale_classifier.py"],       0),
    ("deepbayes",   [sys.executable, "method/deepbayes_classifier.py"],   0),
    ("gbf",         [sys.executable, "method/gbf_classifier.py"],         0),
    ("kalman",      [sys.executable, "method/kalman.py"],                 0),
]
ALL_METHOD_NAMES = [m[0] for m in ALL_METHODS]

TRAIN_SCRIPTS = [
    "method/cvae_train.py",
    "method/nn_train.py",
    "method/scale_train.py",
    "method/deepbayes_train.py",
]

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

_ACC_RE      = re.compile(r"Accuracy:\s+([\d.]+)")
_COV_RE      = re.compile(r"Coverage\s+\(@75%\):\s+([\d.]+)")
_BRIER_RE    = re.compile(r"Brier score:\s+([\d.]+)")
_ECE_RE      = re.compile(r"ECE\s+\(\d+ bins\):\s+([\d.]+)")
_MACRO_F1_RE = re.compile(r"Macro\s+F1\s*:\s*([\d.]+)")


def parse_metrics_blocks(stdout: str) -> list:
    accs      = [float(x) for x in _ACC_RE.findall(stdout)]
    covs      = [float(x) for x in _COV_RE.findall(stdout)]
    briers    = [float(x) for x in _BRIER_RE.findall(stdout)]
    eces      = [float(x) for x in _ECE_RE.findall(stdout)]
    macro_f1s = [float(x) for x in _MACRO_F1_RE.findall(stdout)]
    n = min(len(accs), len(covs), len(briers), len(eces))
    return [
        {"accuracy": accs[i], "macro_f1": macro_f1s[i] if i < len(macro_f1s) else float("nan"),
         "coverage_75": covs[i], "brier": briers[i], "ece": eces[i]}
        for i in range(n)
    ]


def run_once(cmd: list, noise_std: float, timeout) -> str:
    full_cmd = cmd + ["--noise-std", str(noise_std)]
    try:
        proc = subprocess.run(
            full_cmd, capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode != 0:
            print(f"\n  [STDERR] {proc.stderr[-400:]}", file=sys.stderr)
            return None
        return proc.stdout
    except subprocess.TimeoutExpired:
        print(f"\n  [TIMEOUT after {timeout}s]", file=sys.stderr)
        return None
    except Exception as exc:
        print(f"\n  [ERROR] {exc}", file=sys.stderr)
        return None


def csv_path(out_dir: str, method_name: str) -> str:
    return os.path.join(out_dir, f"{method_name}.csv")


def next_run_index(path: str, method: str, noise: float) -> int:
    """Return the next run index for (method, noise_std) in an existing CSV."""
    if not os.path.exists(path):
        return 1
    max_run = 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if float(row["noise_std"]) == noise:
                max_run = max(max_run, int(row["run"]))
    return max_run + 1


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run MIT-BIH AAMI benchmark classifiers and save per-method CSV files")
    parser.add_argument("--methods",  nargs="+", default=None,
                        choices=ALL_METHOD_NAMES,
                        help="Methods to run (default: all)")
    parser.add_argument("--noise",    nargs="+", type=float,
                        default=DEFAULT_NOISE,
                        metavar="STD",
                        help="Gaussian noise std levels to test (applied to z-score beats)")
    parser.add_argument("--n-runs",   type=int, default=DEFAULT_NRUNS,
                        help="Runs per (method, noise) cell")
    parser.add_argument("--out-dir",  type=str, default=DEFAULT_OUTDIR,
                        help="Output directory (default: benchmark/)")
    parser.add_argument("--timeout",  type=int, default=None,
                        help="Per-run timeout in seconds (default: no limit). "
                             "gbf/hmmnn may need 300+s.")
    parser.add_argument("--train", action="store_true",
                        help="Run all training scripts before the benchmark")
    args = parser.parse_args()

    if args.train:
        print("=" * 60)
        print("Training phase")
        print("=" * 60)
        for script in TRAIN_SCRIPTS:
            print(f"\nTraining: {script}")
            subprocess.run([sys.executable, script], check=True)
        print("\nTraining complete.\n")

    selected = set(args.methods) if args.methods else set(ALL_METHOD_NAMES)
    methods  = [m for m in ALL_METHODS if m[0] in selected]

    if not methods:
        print("No methods matched. Available:", ALL_METHOD_NAMES)
        sys.exit(1)

    noise_levels = sorted(args.noise)
    os.makedirs(args.out_dir, exist_ok=True)

    total_cells = len(methods) * len(noise_levels) * args.n_runs
    done        = 0
    wall_start  = time.time()

    FIELDNAMES = ["method", "noise_std", "run"] + METRICS

    for name, cmd, block_idx in methods:
        path        = csv_path(args.out_dir, name)
        file_exists = os.path.exists(path)

        with open(path, "a", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=FIELDNAMES)
            if not file_exists:
                writer.writeheader()

            for noise in noise_levels:
                start_run = next_run_index(path, name, noise)

                print(f"\n{'─'*60}")
                print(f"  {name}  |  noise_std={noise:.2f}"
                      f"  (runs {start_run}–{start_run + args.n_runs - 1})")
                print(f"{'─'*60}")

                cell_metrics = []
                for i in range(args.n_runs):
                    run_idx = start_run + i
                    done   += 1
                    elapsed = time.time() - wall_start
                    pct     = 100 * done / total_cells
                    print(f"  [{done:>3}/{total_cells}  {pct:4.0f}%  {elapsed:6.0f}s]"
                          f"  run {run_idx} ...", end=" ", flush=True)

                    stdout = run_once(cmd, noise, args.timeout)
                    if stdout is None:
                        print("FAILED")
                        continue

                    blocks = parse_metrics_blocks(stdout)
                    if block_idx >= len(blocks):
                        print(f"PARSE ERROR (got {len(blocks)} blocks, "
                              f"need index {block_idx})")
                        print("  stdout tail:", stdout[-300:])
                        continue

                    m = blocks[block_idx]
                    cell_metrics.append(m)
                    print(f"acc={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}"
                          f"  cov={m['coverage_75']:.4f}"
                          f"  brier={m['brier']:.4f}  ece={m['ece']:.4f}")

                    writer.writerow({
                        "method":    name,
                        "noise_std": noise,
                        "run":       run_idx,
                        **m,
                    })
                    fout.flush()

                if cell_metrics:
                    for metric in METRICS:
                        vals = [r[metric] for r in cell_metrics]
                        print(f"    {metric:12s}  "
                              f"mean={np.mean(vals):.4f}  std={np.std(vals):.4f}")

        print(f"\n  Saved → {path}")

    total_time = time.time() - wall_start
    print(f"\nAll done. Wall-clock time: {total_time / 60:.1f} min")
    print(f"Results in: {args.out_dir}/")


if __name__ == "__main__":
    main()
