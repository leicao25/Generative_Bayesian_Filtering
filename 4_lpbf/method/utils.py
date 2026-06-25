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
)

# Canonical LPBF hold-out test plates (shared by all classifiers / benchmarks).
DEFAULT_TEST_SAMPLE_IDS = "136,137,138,140,141,142,143,145,146"
DEFAULT_TEST_SAMPLE_ID_SET = frozenset({136, 137, 138, 140, 141, 142, 143, 145, 146})


def parse_sample_ids(sample_ids: str) -> set[int]:
    """Parse comma-separated sample ids, e.g. ``136,137,138``."""
    return {int(part.strip()) for part in sample_ids.split(",") if part.strip()}


def default_test_sample_id_set() -> set[int]:
    """Return the canonical test sample_id set."""
    return set(DEFAULT_TEST_SAMPLE_ID_SET)


# ---------------------------------------------------------------------------
# LPBF-specific metrics (extend base metrics with precision / recall / F1 / AUC)
# ---------------------------------------------------------------------------

def _binary_auc(scores: np.ndarray, labels_bin: np.ndarray) -> float:
    """ROC AUC for binary labels via Mann-Whitney U (rank-sum)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels_bin = np.asarray(labels_bin, dtype=np.int64)
    pos_mask = labels_bin == 1
    n_pos = int(pos_mask.sum())
    n_neg = int((labels_bin == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels_bin[order]
    sorted_ranks = np.empty(len(scores), dtype=np.float64)

    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        sorted_ranks[i : j + 1] = avg_rank
        i = j + 1

    rank_pos = sorted_ranks[sorted_labels == 1].sum()
    return float((rank_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def precision_recall_f1(probs: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """
    Precision / recall / F1 from argmax predictions (same rule as accuracy).

    Binary (C=2): metrics for positive class 1.
    Multiclass: macro average over classes.
    """
    preds = probs.argmax(dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy().astype(np.int64)
    num_classes = int(probs.size(1))

    def _prf_for_class(positive_class: int) -> tuple[float, float, float]:
        tp = int(np.sum((preds == positive_class) & (labels_np == positive_class)))
        fp = int(np.sum((preds == positive_class) & (labels_np != positive_class)))
        fn = int(np.sum((preds != positive_class) & (labels_np == positive_class)))
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        return precision, recall, f1

    if num_classes == 2:
        precision, recall, f1 = _prf_for_class(1)
    else:
        scores = [_prf_for_class(c) for c in range(num_classes)]
        precision = float(np.mean([s[0] for s in scores]))
        recall = float(np.mean([s[1] for s in scores]))
        f1 = float(np.mean([s[2] for s in scores]))

    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def roc_auc(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """
    ROC AUC from predicted probabilities.

    Binary (C=2): AUC for positive class 1.
    Multiclass: macro one-vs-rest AUC over classes present in both labels and scores.
    """
    probs_np = probs.detach().cpu().numpy()
    labels_np = labels.cpu().numpy().astype(np.int64)
    num_classes = probs_np.shape[1]

    if num_classes == 2:
        return _binary_auc(probs_np[:, 1], labels_np)

    aucs: list[float] = []
    for c in range(num_classes):
        labels_bin = (labels_np == c).astype(np.int64)
        auc_c = _binary_auc(probs_np[:, c], labels_bin)
        if not np.isnan(auc_c):
            aucs.append(auc_c)
    return float(np.mean(aucs)) if aucs else float("nan")


def compute_and_print_metrics(all_probs: torch.Tensor, all_labels: torch.Tensor,
                              misclass_counter=None,
                              cov_thresholds=(0.75,),
                              ece_n_bins: int = ECE_N_BINS) -> dict:
    """
    Compute accuracy, precision, recall, F1, AUC, Brier score, ECE, coverage and print them.

    all_probs:  (N, class_size) probability distributions
    all_labels: (N,) integer ground-truth labels
    ece_n_bins: number of equal-width bins for ECE (default ``ECE_N_BINS`` = 5).

    Returns dict with keys: accuracy, precision, recall, f1, auc, brier, ece, coverage_75
    """
    accuracy = all_probs.argmax(dim=1).eq(all_labels).float().mean().item()
    prf      = precision_recall_f1(all_probs, all_labels)
    auc      = roc_auc(all_probs, all_labels)
    bs       = brier_score(all_probs, all_labels)
    ece      = expected_calibration_error(all_probs, all_labels, n_bins=ece_n_bins)
    coverage = coverage_probability(all_probs, all_labels, thresholds=cov_thresholds)

    if misclass_counter:
        (most_true, most_pred), count = misclass_counter.most_common(1)[0]
        print(f"Most misclassified: true={most_true} predicted={most_pred} ({count} times)")
    else:
        print("No misclassifications.")
    print(f"Accuracy:            {accuracy:.4f}")
    print(f"Precision:           {prf['precision']:.4f}")
    print(f"Recall:              {prf['recall']:.4f}")
    print(f"F1:                  {prf['f1']:.4f}")
    print(f"AUC:                 {auc:.4f}")
    for thresh, cov in coverage.items():
        print(f"Coverage (@{thresh:.0%}):   {cov:.4f}")
    print(f"Brier score:         {bs:.4f}")
    print(f"ECE ({ece_n_bins} bins):       {ece:.4f}")

    result = dict(accuracy=accuracy, brier=bs, ece=ece, auc=auc, **prf)
    for thresh, cov in coverage.items():
        key = f"coverage_{int(thresh*100)}"
        result[key] = cov
    return result


# ---------------------------------------------------------------------------
# Transition matrix estimation
# ---------------------------------------------------------------------------

def estimate_transition_matrix_from_sequences(
    seq_labels: list[np.ndarray],
    num_classes: int,
) -> np.ndarray:
    """
    Estimate transition matrix from label sequences (LPBF: one array per sample_id).

    A[i, j] = P(next state = j | current state = i).
    """
    counts = np.zeros((num_classes, num_classes), dtype=np.float64)
    for seq in seq_labels:
        seq = np.asarray(seq, dtype=np.int64)
        if seq.shape[0] < 2:
            continue
        np.add.at(counts, (seq[:-1], seq[1:]), 1)
    row_sums = counts.sum(axis=1, keepdims=True)
    return counts / np.maximum(row_sums, 1e-12)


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
# Add Gaussian Noise
# ---------------------------------------------------------------------------

def add_gaussian_noise(images: torch.Tensor, amplitude: float) -> torch.Tensor:
    """
    Add i.i.d. Gaussian noise to tensor values.

    Args:
        images:    Tensor of arbitrary shape (e.g. ``(N, C, H, W)`` or ``(N, D, H, W)``)
        amplitude: Standard deviation of noise; samples are drawn from ``N(0, amplitude**2)``

    Returns:
        Noisy tensor with the same shape and dtype as ``images``
    """
    if amplitude < 0.0:
        raise ValueError(f"amplitude must be >= 0, got {amplitude}")
    if amplitude == 0.0:
        return images.clone()
    return images.clone() + amplitude * torch.randn_like(images)
