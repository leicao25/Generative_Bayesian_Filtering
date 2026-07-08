#!/usr/bin/env python3
"""One-click full reproduction of the Temporal Fashion-MNIST experiment.

Runs dataset generation, training + full benchmark (all methods across all
noise levels), summary, and plotting in order.
Training and the benchmark sweep require a GPU to run in reasonable time.
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("Generate dataset", [sys.executable, "dataset_generation.py"]),
    ("Train models + run benchmark", [sys.executable, "benchmark_run.py", "--train"]),
    ("Summarize benchmark", [sys.executable, "benchmark_summary.py"]),
    ("Plot benchmark", [sys.executable, "plot_benchmark.py"]),
]


def run_steps(steps):
    os.chdir(HERE)
    start = time.time()
    for i, (name, cmd) in enumerate(steps, 1):
        print(f"\n{'=' * 60}\n[{i}/{len(steps)}] {name}\n{'>'} {' '.join(cmd)}\n{'=' * 60}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"\nStep failed: {name} (exit code {result.returncode})", file=sys.stderr)
            sys.exit(result.returncode)
    print(f"\nAll steps finished in {(time.time() - start) / 60:.1f} min.")


if __name__ == "__main__":
    run_steps(STEPS)
