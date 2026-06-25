#!/usr/bin/env python3
"""
benchmark_run.py – run LPBF classifiers across noise levels and save per-method CSVs.

Each method's results append to  benchmark/<method>.csv
so you can re-run one method without overwriting others.

Prerequisites (train once before benchmarking):
  nn / hmmnn     → outputs/nn_train/final_model.pt
  cvae / gbf     → outputs/cvae_train/final_model.pt
  scale          → outputs/scale_train/final_model.pt
  deepbayes      → outputs/deepbayes_train/final_model.pt
  kalman         → no NN checkpoint (estimates H, A, Q from train sequences)

Usage
-----
    # All methods, default noise=0.07, 5 runs each
    nohup python -u benchmark_run.py > benchmark_run.log 2>&1 &

    # Train all models first, then run benchmark
    python benchmark_run.py --train

    # Subset only
    python benchmark_run.py --methods nn cvae gbf

    # Custom noise and run count
    python benchmark_run.py --noise 0 0.1 0.2 0.3 --n-runs 3

    # Quick smoke-test
    python benchmark_run.py --methods nn --n-runs 1 --noise 0
"""

from __future__ import annotations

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

DEFAULT_TEST_SAMPLE_IDS = "136,137,138,140,141,142,143,145,146"
DEFAULT_NOISE = [0.07]
DEFAULT_NRUNS = 5
DEFAULT_BASE_SEED = 42
DEFAULT_OUTDIR = "benchmark"
METRICS = ["accuracy", "precision", "recall", "f1", "auc", "coverage_75", "brier", "ece"]

# (name, base_command, metrics_block_index, default_timeout_seconds, supports_seed)
# block_index: which metrics block in stdout (0 = final summary from utils).
ALL_METHODS = [
    ("nn",        [sys.executable, "method/nn_classifier.py"],        0, 7_200, True),
    ("cvae",      [sys.executable, "method/cvae_classifier.py"],      0, 14_400, True),
    ("scale",     [sys.executable, "method/scale_classifier.py"],     0, 14_400, True),
    ("deepbayes", [sys.executable, "method/deepbayes_classifier.py"], 0, 14_400, True),
    ("gbf",       [sys.executable, "method/gbf_classifier.py"],       0, 43_200, True),
    ("hmmnn",     [sys.executable, "method/hmmnn_classifier.py"],     0, 7_200, True),
    ("kalman",    [sys.executable, "method/kalman.py"],               0, 86_400, False),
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

_ACC_RE = re.compile(r"Accuracy:\s+([\d.]+)")
_PREC_RE = re.compile(r"Precision:\s+([\d.]+)")
_REC_RE = re.compile(r"Recall:\s+([\d.]+)")
_F1_RE = re.compile(r"F1:\s+([\d.]+)")
_AUC_RE = re.compile(r"AUC:\s+([\d.]+|nan)")
_COV_RE = re.compile(r"Coverage\s+\(@75%\):\s+([\d.]+)")
_BRIER_RE = re.compile(r"Brier score:\s+([\d.]+)")
_ECE_RE = re.compile(r"ECE\s+\(\d+ bins\):\s+([\d.]+)")


def _parse_float(value: str) -> float:
    return float("nan") if value == "nan" else float(value)


def parse_metrics_blocks(stdout: str) -> list[dict[str, float]]:
    accs = [float(x) for x in _ACC_RE.findall(stdout)]
    precs = [float(x) for x in _PREC_RE.findall(stdout)]
    recs = [float(x) for x in _REC_RE.findall(stdout)]
    f1s = [float(x) for x in _F1_RE.findall(stdout)]
    aucs = [_parse_float(x) for x in _AUC_RE.findall(stdout)]
    covs = [float(x) for x in _COV_RE.findall(stdout)]
    briers = [float(x) for x in _BRIER_RE.findall(stdout)]
    eces = [float(x) for x in _ECE_RE.findall(stdout)]
    n = min(len(accs), len(precs), len(recs), len(f1s), len(aucs), len(covs), len(briers), len(eces))
    return [
        {
            "accuracy": accs[i],
            "precision": precs[i],
            "recall": recs[i],
            "f1": f1s[i],
            "auc": aucs[i],
            "coverage_75": covs[i],
            "brier": briers[i],
            "ece": eces[i],
        }
        for i in range(n)
    ]


def run_once(
    cmd: list[str],
    noise_amplitude: float,
    sample_ids: str,
    timeout: int | None,
    seed: int,
    supports_seed: bool,
) -> str | None:
    full_cmd = cmd + [
        "--noise-amplitude",
        str(noise_amplitude),
        "--sample-ids",
        sample_ids,
    ]
    if supports_seed:
        full_cmd += ["--seed", str(seed)]
    try:
        proc = subprocess.run(
            full_cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-600:]
            print(f"\n  [FAILED exit={proc.returncode}]\n{tail}", file=sys.stderr)
            return None
        return proc.stdout + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        print(f"\n  [TIMEOUT after {timeout}s]", file=sys.stderr)
        return None
    except Exception as exc:
        print(f"\n  [ERROR] {exc}", file=sys.stderr)
        return None


def csv_path(out_dir: str, method_name: str) -> str:
    return os.path.join(out_dir, f"{method_name}.csv")


def next_run_index(path: str, method: str, noise: float) -> int:
    """Return the next run index for (method, noise_amplitude) in an existing CSV."""
    if not os.path.exists(path):
        return 1
    max_run = 0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return 1
        noise_key = "noise_amplitude" if "noise_amplitude" in reader.fieldnames else "flip_ratio"
        for row in reader:
            if row.get("method") == method and float(row[noise_key]) == noise:
                max_run = max(max_run, int(row["run"]))
    return max_run + 1


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LPBF benchmark classifiers and save per-method CSV files",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        choices=ALL_METHOD_NAMES,
        help="Methods to run (default: all)",
    )
    parser.add_argument(
        "--noise",
        nargs="+",
        type=float,
        default=DEFAULT_NOISE,
        metavar="AMP",
        help="Gaussian noise amplitude (--noise-amplitude) levels to test",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=DEFAULT_NRUNS,
        help="Runs per (method, noise) cell",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUTDIR,
        help="Output directory (default: benchmark/)",
    )
    parser.add_argument(
        "--sample-ids",
        type=str,
        default=DEFAULT_TEST_SAMPLE_IDS,
        help=f"Test sample_id list passed to each classifier (default: {DEFAULT_TEST_SAMPLE_IDS})",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Per-run timeout in seconds (overrides per-method defaults)",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=DEFAULT_BASE_SEED,
        help="Seed for run 1; run k uses base_seed + (k - 1) (default: 42)",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run all training scripts before the benchmark",
    )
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
    methods = [m for m in ALL_METHODS if m[0] in selected]

    if not methods:
        print("No methods matched. Available:", ALL_METHOD_NAMES)
        sys.exit(1)

    noise_levels = sorted(args.noise)
    os.makedirs(args.out_dir, exist_ok=True)

    total_cells = len(methods) * len(noise_levels) * args.n_runs
    done = 0
    wall_start = time.time()

    fieldnames = ["method", "noise_amplitude", "run", "seed", "sample_ids"] + METRICS

    for name, cmd, block_idx, default_timeout, supports_seed in methods:
        path = csv_path(args.out_dir, name)
        file_exists = os.path.exists(path)
        run_timeout = args.timeout if args.timeout is not None else default_timeout

        with open(path, "a", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()

            for noise in noise_levels:
                start_run = next_run_index(path, name, noise)

                print(f"\n{'─' * 60}")
                print(
                    f"  {name}  |  noise_amplitude={noise:.2f}"
                    f"  (runs {start_run}–{start_run + args.n_runs - 1})"
                )
                if run_timeout:
                    print(f"  timeout={run_timeout}s")
                print(f"{'─' * 60}")

                cell_metrics: list[dict[str, float]] = []
                for i in range(args.n_runs):
                    run_idx = start_run + i
                    seed = args.base_seed + (run_idx - 1)
                    done += 1
                    elapsed = time.time() - wall_start
                    pct = 100 * done / total_cells
                    seed_note = f"seed={seed}" if supports_seed else "seed=n/a"
                    print(
                        f"  [{done:>3}/{total_cells}  {pct:4.0f}%  {elapsed:6.0f}s]"
                        f"  run {run_idx} ({seed_note}) ...",
                        end=" ",
                        flush=True,
                    )

                    stdout = run_once(
                        cmd,
                        noise,
                        args.sample_ids,
                        run_timeout,
                        seed,
                        supports_seed,
                    )
                    if stdout is None:
                        print("FAILED")
                        continue

                    blocks = parse_metrics_blocks(stdout)
                    if block_idx >= len(blocks):
                        print(
                            f"PARSE ERROR (got {len(blocks)} blocks, need index {block_idx})"
                        )
                        print("  stdout tail:", stdout[-400:])
                        continue

                    m = blocks[block_idx]
                    cell_metrics.append(m)
                    print(
                        f"acc={m['accuracy']:.4f}  f1={m['f1']:.4f}  auc={m['auc']:.4f}"
                        f"  cov={m['coverage_75']:.4f}  brier={m['brier']:.4f}  ece={m['ece']:.4f}"
                    )

                    writer.writerow(
                        {
                            "method": name,
                            "noise_amplitude": noise,
                            "run": run_idx,
                            "seed": seed if supports_seed else "",
                            "sample_ids": args.sample_ids,
                            **m,
                        }
                    )
                    fout.flush()

                if cell_metrics:
                    for metric in METRICS:
                        vals = [r[metric] for r in cell_metrics]
                        print(
                            f"    {metric:12s}  "
                            f"mean={np.mean(vals):.4f}  std={np.std(vals):.4f}"
                        )

        print(f"\n  Saved → {path}")

    total_time = time.time() - wall_start
    print(f"\nAll done. Wall-clock time: {total_time / 60:.1f} min")
    print(f"Results in: {args.out_dir}/")
    print("Summarise with: python benchmark_summary.py")


if __name__ == "__main__":
    main()
