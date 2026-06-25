import os
import sys

import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
from metrics import (  # noqa: E402
    ECE_N_BINS,
    brier_score,
    expected_calibration_error,
    coverage_probability,
    compute_and_print_metrics,
)


# ---------------------------------------------------------------------------
# Transition matrix estimation
# ---------------------------------------------------------------------------

def estimate_transition_matrix(train_path: str, num_classes: int, n_seq: int = None):
    """
    Estimate transition matrix A from training label sequences.
    A[i,j] = P(next state = j | current state = i).

    train_path: path to .pt file with key "labels" of shape (N, T)
    n_seq:      number of sequences to use (None = all)
    """
    data = torch.load(train_path, map_location="cpu")
    seq_labels = data["labels"].long().numpy()   # (N, T)
    if n_seq is not None:
        seq_labels = seq_labels[:n_seq]
    counts = np.zeros((num_classes, num_classes), dtype=np.float64)
    for seq in seq_labels:
        np.add.at(counts, (seq[:-1], seq[1:]), 1)
    row_sums = counts.sum(axis=1, keepdims=True)
    return counts / np.maximum(row_sums, 1e-12)


# ---------------------------------------------------------------------------
# Add Gaussian Noise  (ECG augmentation / robustness testing)
# ---------------------------------------------------------------------------

def add_gaussian_noise(signals: torch.Tensor, std: float) -> torch.Tensor:
    """
    Add i.i.d. Gaussian noise to ECG beat signals.

    Args:
        signals: Tensor of any shape, typically (N, 1, L) after z-score normalisation.
        std:     Standard deviation of the noise (in the same units as the signal).
                 A value of 0.05–0.20 is a reasonable range for z-score normalised beats.

    Returns:
        Noisy tensor with the same shape as ``signals``.
    """
    if std < 0:
        raise ValueError(f"std must be >= 0, got {std}")
    if std == 0.0:
        return signals
    return signals + torch.randn_like(signals) * std
