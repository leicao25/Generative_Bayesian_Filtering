"""Kalman filter baseline for temporal sequences."""

import argparse
import os

import numpy as np
import torch

from utils import add_pixel_flip_noise, compute_and_print_metrics

DEFAULT_DATA  = "data/temporal_mnist_test.pt"
DEFAULT_TRAIN = "data/temporal_mnist_train.pt"


def load_test_sequences(data_path):
    """Return images (N,T,784) and labels (N,T) as numpy arrays."""
    data = torch.load(data_path, map_location="cpu")
    images = data["images"].float().numpy()   # (N, T, H, W)
    labels = data["labels"].long().numpy()    # (N, T)
    N, T, H, W = images.shape
    images = images.reshape(N, T, H * W)      # (N, T, 784)
    return images, labels


def load_train_sequences(train_path, flip_ratio=0.0):
    """
    Load training data.
    Returns flat_images (N*T, 784), flat_labels (N*T,), seq_labels (N, T).
    seq_labels preserves sequence structure needed for estimating A.
    """
    data = torch.load(train_path, map_location="cpu")
    images = data["images"].float()      # (N, T, H, W)
    labels = data["labels"].long()       # (N, T)
    N, T, H, W = images.shape
    seq_labels = labels.numpy()          # (N, T)
    images = images.view(N * T, 1, H, W)
    if flip_ratio > 0.0:
        images = add_pixel_flip_noise(images, flip_ratio)
    flat_images = images.view(N * T, H * W).numpy()
    flat_labels = labels.view(N * T).numpy()
    return flat_images, flat_labels, seq_labels


def estimate_H_and_sigma2(images, labels, num_classes):
    """Estimate observation matrix and observation noise variance."""
    obs_dim = images.shape[1]
    H = np.zeros((obs_dim, num_classes))
    for c in range(num_classes):
        H[:, c] = images[labels == c].mean(axis=0)
    residuals = images - H[:, labels].T          # (N, 784)
    sigma2 = (residuals ** 2).mean()
    return H, sigma2


def estimate_A_least_squares(seq_labels, num_classes):
    """Estimate transition matrix from training label sequences."""
    rows_curr = []
    rows_next = []
    for seq in seq_labels:
        s = np.asarray(seq, dtype=np.int64)
        for t in range(s.shape[0] - 1):
            zc = np.zeros(num_classes, dtype=np.float64)
            zn = np.zeros(num_classes, dtype=np.float64)
            zc[int(s[t])] = 1.0
            zn[int(s[t + 1])] = 1.0
            rows_curr.append(zc)
            rows_next.append(zn)

    if not rows_curr:
        return np.ones((num_classes, num_classes), dtype=np.float64) / num_classes

    Z_curr = np.stack(rows_curr, axis=0)
    Z_next = np.stack(rows_next, axis=0)
    A, *_ = np.linalg.lstsq(Z_curr, Z_next, rcond=None)

    origins = Z_curr.sum(axis=0) > 0
    for i in range(num_classes):
        if not origins[i]:
            A[i] = 1.0 / num_classes

    return A


def estimate_Q_full(seq_labels, A, eps=1e-8):
    """Estimate process noise covariance from label-transition residuals."""
    C = A.shape[0]
    residuals = []
    for seq in seq_labels:
        for t in range(seq.shape[0] - 1):
            z = np.zeros(C, dtype=np.float64)
            z[int(seq[t])] = 1.0
            zn = np.zeros(C, dtype=np.float64)
            zn[int(seq[t + 1])] = 1.0
            pred = A.T @ z
            residuals.append(zn - pred)
    R = np.stack(residuals, axis=0)
    if R.shape[0] < 2:
        return np.eye(C, dtype=np.float64) * eps
    Q = np.cov(R, rowvar=False)
    Q = np.atleast_2d(Q)
    Q = (Q + Q.T) / 2.0
    Q = Q + eps * np.eye(C, dtype=np.float64)
    return Q


def kalman_filter_sequence(images_seq, A, H, sigma2, Q, x0, P0, ridge=1e-10):
    """Run Kalman filter on one image sequence."""
    T = images_seq.shape[0]
    C = A.shape[0]
    I_c = np.eye(C)
    inv_sigma2 = 1.0 / sigma2
    HtH = H.T @ H

    x, P = x0.copy(), P0.copy()
    states = np.zeros((T, C))

    for t in range(T):

        x_prior = A.T @ x
        P_prior = A.T @ P @ A + Q

        P_inv = np.linalg.inv(P_prior + ridge * I_c)
        M = P_inv + inv_sigma2 * HtH
        K = inv_sigma2 * np.linalg.solve(M, H.T)

        innov = images_seq[t] - H @ x_prior
        x = x_prior + K @ innov
        P = (I_c - K @ H) @ P_prior

        states[t] = x

    return states


def main():
    parser = argparse.ArgumentParser(
        description="Kalman filter classifier (no NN) — all parameters from training data")
    parser.add_argument("--data",       type=str,   default=DEFAULT_DATA)
    parser.add_argument("--train-data", type=str,   default=DEFAULT_TRAIN)
    parser.add_argument("--class-size", type=int,   default=4)
    parser.add_argument("--flip-ratio", type=float, default=0)
    args = parser.parse_args()

    print(f"flip_ratio={args.flip_ratio}")

    # --- Estimate all parameters from training data ---
    print("\nEstimating parameters from training data...")
    train_images, train_labels, seq_labels = load_train_sequences(
        args.train_data, flip_ratio=0.0)

    A = estimate_A_least_squares(seq_labels, args.class_size)
    H, sigma2 = estimate_H_and_sigma2(train_images, train_labels, args.class_size)
    Q = estimate_Q_full(seq_labels, A)

    print(f"A (estimated):\n{np.round(A, 4)}")
    print(f"H shape: {H.shape}  sigma^2={sigma2:.6f}")
    print(f"Q (estimated, full):\n{np.round(Q, 6)}")

    # --- Load test sequences (images + labels only) ---
    images, labels = load_test_sequences(args.data)
    if args.flip_ratio > 0.0:
        flat = torch.from_numpy(images.reshape(-1, 1, 28, 28))
        flat = add_pixel_flip_noise(flat, args.flip_ratio).numpy()
        images = flat.reshape(images.shape[0], images.shape[1], 784)

    N, T = labels.shape
    print(f"Test sequences: N={N}  T={T}  total_frames={N * T}")

    x0 = np.ones(args.class_size) / args.class_size
    P0 = np.eye(args.class_size) * 0.1

    # Kalman filter
    print("\nRunning Kalman filter...")
    all_states = []   # collect raw state vectors for metric computation
    kalman_preds = np.zeros((N, T), dtype=np.int32)
    for n in range(N):
        states = kalman_filter_sequence(images[n], A, H, sigma2, Q, x0, P0)
        kalman_preds[n] = states.argmax(axis=1)
        all_states.append(states)               # (T, C)
        print(f"  Sequence {n + 1}/{N} filtered.")

    # Convert raw states to probability distributions via softmax
    all_states_np = np.concatenate(all_states, axis=0)          # (N*T, C)
    all_probs  = torch.tensor(all_states_np, dtype=torch.float32)
    all_probs  = torch.softmax(all_probs, dim=1)
    all_labels = torch.tensor(labels.ravel(), dtype=torch.long)

    print(f"\n=== Summary ===")
    m = compute_and_print_metrics(all_probs, all_labels)

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "kalman_classification_result.txt")
    with open(out_path, "a") as f:
        f.write(
            f"method=kalman flip_ratio={args.flip_ratio:.3f} "
            f"Q={np.array2string(Q, precision=6, separator=',')} "
            f"accuracy={m['accuracy']:.4f} coverage_75={m['coverage_75']:.4f} "
            f"brier={m['brier']:.4f} ece={m['ece']:.4f}\n"
        )
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
