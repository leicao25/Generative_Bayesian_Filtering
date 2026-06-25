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
# Add Pixel Flip Noise
# ---------------------------------------------------------------------------

def add_pixel_flip_noise(images: torch.Tensor, flip_ratio: float) -> torch.Tensor:
    """
    Randomly flip pixels in binary images (invert: 0→1, 1→0).

    Args:
        images:     Tensor of shape (N, C, H, W) or (C, H, W), values in [0, 1]
        flip_ratio: Fraction of pixels to flip, e.g. 0.1 means 10%

    Returns:
        Noisy images tensor with same shape, values in [0, 1]
    """
    if not (0.0 <= flip_ratio <= 1.0):
        raise ValueError(f"flip_ratio must be in [0, 1], got {flip_ratio}")

    images = images.clone()
    mask = torch.rand_like(images) < flip_ratio
    images[mask] = 1.0 - images[mask]
    return images
