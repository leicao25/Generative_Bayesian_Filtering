"""
Kalman filter classifier for LPBF temporal sequences — no neural network.

Each plate (sample_id) is one sequence of 3D NIR windows in time order.
Windows are flattened to y_t in R^D and used as observations.

Belief state x_t in R^C (C=2 for LPBF binary labels):
  x_t = A^T x_{t-1} + w_t   (state transition,  w ~ N(0, Q))
  y_t = H x_t + v_t         (observation,       v ~ N(0, sigma^2 * I))

Parameters estimated from training sample_ids only (default 1–65).
Test on selected sample_ids (default: utils.DEFAULT_TEST_SAMPLE_IDS).

Usage:
    python kalman.py
    python kalman.py --noise-amplitude 0.1
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from utils import DEFAULT_TEST_SAMPLE_IDS, add_gaussian_noise, compute_and_print_metrics, parse_sample_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kalman filter classifier on LPBF sequences (no NN)",
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/kalman"))
    parser.add_argument("--train-min-sample-id", type=int, default=1)
    parser.add_argument("--train-max-sample-id", type=int, default=65)
    parser.add_argument(
        "--sample-ids",
        type=str,
        default=DEFAULT_TEST_SAMPLE_IDS,
        help=f"Comma-separated test sample_id list (default: {DEFAULT_TEST_SAMPLE_IDS})",
    )
    parser.add_argument(
        "--noise-amplitude",
        type=float,
        default=0.07,
        help="Gaussian noise std on volumes before flattening",
    )
    parser.add_argument("--ridge", type=float, default=1e-10, help="Regularization in Kalman update")
    return parser.parse_args()


def load_dataset_arrays(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    x_path = dataset_dir / "X.npy"
    y_path = dataset_dir / "y.npy"
    infos_path = dataset_dir / "infos.json"
    for path in (x_path, y_path, infos_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")

    x = np.load(x_path)
    y = np.load(y_path).astype(np.int64)
    with open(infos_path, "r", encoding="utf-8") as f:
        infos = json.load(f)

    if len(x) != len(y) or len(x) != len(infos):
        raise ValueError("X, y, and infos must have the same length.")
    return x, y, infos


def group_sequences_by_sample_id(
    x: np.ndarray,
    y: np.ndarray,
    infos: list[dict],
    sample_id_set: set[int] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """
    Group flat dataset rows into temporal sequences per sample_id.
    Frames within a sequence are sorted by start_frame.
    """
    buckets: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for idx, info in enumerate(infos):
        sid = str(info["sample_id"])
        sid_int = int(sid)
        if sample_id_set is not None and sid_int not in sample_id_set:
            continue
        start_frame = int(info.get("start_frame", idx))
        buckets[sid].append((start_frame, idx))

    image_seqs: list[np.ndarray] = []
    label_seqs: list[np.ndarray] = []
    sample_ids: list[str] = []

    for sid in sorted(buckets.keys(), key=lambda s: int(s)):
        ordered = sorted(buckets[sid], key=lambda item: item[0])
        indices = [idx for _, idx in ordered]
        volumes = x[indices]
        flat = volumes.reshape(len(indices), -1).astype(np.float64)
        image_seqs.append(flat)
        label_seqs.append(y[indices].astype(np.int64))
        sample_ids.append(sid)

    if not image_seqs:
        raise ValueError("No sequences found for the given sample_id filter.")

    return image_seqs, label_seqs, sample_ids


def normalize_sequences(
    sequences: list[np.ndarray],
    mean: float,
    std: float,
) -> list[np.ndarray]:
    return [((seq - mean) / std).astype(np.float64) for seq in sequences]


def estimate_H_and_sigma2(images: np.ndarray, labels: np.ndarray, num_classes: int) -> tuple[np.ndarray, float]:
    obs_dim = images.shape[1]
    H = np.zeros((obs_dim, num_classes), dtype=np.float64)
    for c in range(num_classes):
        mask = labels == c
        if not np.any(mask):
            raise ValueError(f"No training frames for class {c}.")
        H[:, c] = images[mask].mean(axis=0)
    residuals = images - H[:, labels].T
    sigma2 = float((residuals**2).mean())
    sigma2 = max(sigma2, 1e-8)
    return H, sigma2


def estimate_A_least_squares(seq_labels: list[np.ndarray], num_classes: int) -> np.ndarray:
    rows_curr: list[np.ndarray] = []
    rows_next: list[np.ndarray] = []

    for seq in seq_labels:
        for t in range(len(seq) - 1):
            zc = np.zeros(num_classes, dtype=np.float64)
            zn = np.zeros(num_classes, dtype=np.float64)
            zc[int(seq[t])] = 1.0
            zn[int(seq[t + 1])] = 1.0
            rows_curr.append(zc)
            rows_next.append(zn)

    if not rows_curr:
        return np.ones((num_classes, num_classes), dtype=np.float64) / num_classes

    z_curr = np.stack(rows_curr, axis=0)
    z_next = np.stack(rows_next, axis=0)
    A, *_ = np.linalg.lstsq(z_curr, z_next, rcond=None)

    origins = z_curr.sum(axis=0) > 0
    for i in range(num_classes):
        if not origins[i]:
            A[i] = 1.0 / num_classes

    return A


def estimate_Q_full(seq_labels: list[np.ndarray], A: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    num_classes = A.shape[0]
    residuals: list[np.ndarray] = []

    for seq in seq_labels:
        for t in range(len(seq) - 1):
            z = np.zeros(num_classes, dtype=np.float64)
            zn = np.zeros(num_classes, dtype=np.float64)
            z[int(seq[t])] = 1.0
            zn[int(seq[t + 1])] = 1.0
            residuals.append(zn - A.T @ z)

    residual_matrix = np.stack(residuals, axis=0)
    if residual_matrix.shape[0] < 2:
        return np.eye(num_classes, dtype=np.float64) * eps

    Q = np.cov(residual_matrix, rowvar=False)
    Q = np.atleast_2d(Q)
    Q = (Q + Q.T) / 2.0
    return Q + eps * np.eye(num_classes, dtype=np.float64)


def kalman_filter_sequence(
    images_seq: np.ndarray,
    A: np.ndarray,
    H: np.ndarray,
    sigma2: float,
    Q: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
    ridge: float = 1e-10,
) -> np.ndarray:
    time_steps = images_seq.shape[0]
    num_classes = A.shape[0]
    identity = np.eye(num_classes)
    inv_sigma2 = 1.0 / sigma2
    hth = H.T @ H

    x = x0.copy()
    P = P0.copy()
    states = np.zeros((time_steps, num_classes), dtype=np.float64)

    for t in range(time_steps):
        x_prior = A.T @ x
        P_prior = A.T @ P @ A + Q

        P_inv = np.linalg.inv(P_prior + ridge * identity)
        M = P_inv + inv_sigma2 * hth
        K = inv_sigma2 * np.linalg.solve(M, H.T)

        innovation = images_seq[t] - H @ x_prior
        x = x_prior + K @ innovation
        P = (identity - K @ H) @ P_prior
        states[t] = x

    return states


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    x, y, infos = load_dataset_arrays(args.dataset_dir)
    num_classes = int(max(y.max(), 0)) + 1
    test_ids = parse_sample_ids(args.sample_ids)
    train_id_set = set(range(args.train_min_sample_id, args.train_max_sample_id + 1))

    print(f"noise_amplitude={args.noise_amplitude}")
    print(f"train sample_id range: [{args.train_min_sample_id}, {args.train_max_sample_id}]")
    print(f"test sample_ids: {args.sample_ids}")
    print(f"num_classes={num_classes}  obs_dim (per frame)={x[0].size}")

    train_images, train_labels, train_sids = group_sequences_by_sample_id(
        x, y, infos, sample_id_set=train_id_set,
    )
    test_images, test_labels, test_sids = group_sequences_by_sample_id(
        x, y, infos, sample_id_set=test_ids,
    )

    flat_train = np.concatenate(train_images, axis=0)
    mean = float(flat_train.mean())
    std = float(flat_train.std())
    if std == 0:
        std = 1.0

    train_images = normalize_sequences(train_images, mean, std)
    test_images = normalize_sequences(test_images, mean, std)

    if args.noise_amplitude > 0.0:
        test_images = [
            add_gaussian_noise(
                torch.from_numpy(seq.astype(np.float32)), args.noise_amplitude
            ).numpy().astype(np.float64)
            for seq in test_images
        ]

    flat_train_norm = np.concatenate(train_images, axis=0)
    flat_labels = np.concatenate(train_labels, axis=0)

    print("\nEstimating parameters from training sequences...")
    A = estimate_A_least_squares(train_labels, num_classes)
    H, sigma2 = estimate_H_and_sigma2(flat_train_norm, flat_labels, num_classes)
    Q = estimate_Q_full(train_labels, A)

    print(f"A (estimated):\n{np.round(A, 4)}")
    print(f"H shape: {H.shape}  sigma^2={sigma2:.6f}")
    print(f"Q (estimated):\n{np.round(Q, 6)}")
    print(f"Train sequences: {len(train_images)}  Test sequences: {len(test_images)}")

    x0 = np.ones(num_classes, dtype=np.float64) / num_classes
    P0 = np.eye(num_classes, dtype=np.float64) * 0.1

    print("\nRunning Kalman filter on test sequences...")
    all_states: list[np.ndarray] = []
    all_true_labels: list[np.ndarray] = []

    for seq_idx, (images_seq, labels_seq, sid) in enumerate(
        zip(test_images, test_labels, test_sids), start=1,
    ):
        states = kalman_filter_sequence(images_seq, A, H, sigma2, Q, x0, P0, ridge=args.ridge)
        all_states.append(states)
        all_true_labels.append(labels_seq)
        preds = states.argmax(axis=1)
        acc = float((preds == labels_seq).mean())
        print(f"  Sequence {seq_idx}/{len(test_images)} sample_id={sid} T={len(labels_seq)} acc={acc:.4f}")

    all_states_np = np.concatenate(all_states, axis=0)
    all_probs = torch.softmax(torch.tensor(all_states_np, dtype=torch.float32), dim=1)
    all_labels = torch.tensor(np.concatenate(all_true_labels, axis=0), dtype=torch.long)

    print("\n=== Summary (all test frames) ===")
    metrics = compute_and_print_metrics(all_probs, all_labels)

    result = {
        "train_sample_id_range": [args.train_min_sample_id, args.train_max_sample_id],
        "test_sample_ids": args.sample_ids,
        "noise_amplitude": args.noise_amplitude,
        "num_classes": num_classes,
        "obs_dim": int(x[0].size),
        "mean": mean,
        "std": std,
        "sigma2": sigma2,
        "A": A.tolist(),
        "Q": Q.tolist(),
        "train_sequence_count": len(train_images),
        "test_sequence_count": len(test_images),
        **metrics,
    }

    with open(args.output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "kalman_classification_result.txt"
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write(
            f"method=kalman_lpbf noise_amplitude={args.noise_amplitude:.4f} "
            f"accuracy={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f} auc={metrics['auc']:.4f} "
            f"coverage_75={metrics['coverage_75']:.4f} "
            f"brier={metrics['brier']:.4f} ece={metrics['ece']:.4f} "
            f"sample_ids={args.sample_ids}\n"
        )

    print(f"\nMetrics saved to {args.output_dir / 'test_metrics.json'}")
    print(f"Summary appended to {summary_path}")


if __name__ == "__main__":
    main()
