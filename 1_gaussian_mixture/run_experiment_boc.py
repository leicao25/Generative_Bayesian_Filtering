#!/usr/bin/env python3
"""One-click full reproduction of the Gaussian mixture experiment.

Runs data generation, training, inference, and plotting in order.
GPU is recommended for the training steps.
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("Generate data", [sys.executable, "data_generation.py"]),
    ("Train CVAE", [sys.executable, "cvae_train.py"]),
    ("Train / evaluate CNN", [sys.executable, "cnn_classifier.py"]),
    ("CVAE inference", [sys.executable, "cvae_classifier.py"]),
    ("Plot posterior", [sys.executable, "plot_posterior.py"]),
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
