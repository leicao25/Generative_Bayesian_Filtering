"""
Kalman filter classifier for temporal MNIST — no neural network.

Images are flattened to y_t in R^784 and used directly as observations.
Belief state x_t is a length-C column (not necessarily ≥0). With A[i,j]=P(j|i)
from training (rows of Z_curr @ A ≈ Z_next), the Markov mean is A^T x:
  x_t = A^T x_{t-1} + w_t   (state transition,  w ~ N(0, Q))
  y_t = H x_t + v_t         (observation,       v ~ N(0, sigma^2 * I))

All parameters estimated from training data only:
  H (784x4): class-conditional mean images (OLS with one-hot inputs)
  sigma^2:   mean within-class pixel variance
  A (4x4):   transition matrix — LS solution min ||Z_curr A - Z_next||_F (one-hot rows)
  Q (C×C):   process noise — empirical Cov of residual z_{t+1} - A^T z_t (one-hot labels)

Standard Kalman update:
  S = H P_prior H^T + R                 (784x784)
  K = P_prior H^T S^{-1}               (4x784)

Efficient implementation (same math): precompute H^T H, then
  K = (P^{-1} + H^T R^{-1} H)^{-1} H^T R^{-1}
with only C×C inverses — avoids building S^{-1} on R^{784×784}.

Usage:
    python kalman.py
    python kalman.py --flip-ratio 0.2
"""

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
    """
    Learn H (784 x num_classes) via OLS with one-hot inputs.
    Reduces to class-conditional means: H[:,c] = mean image of class c.
    sigma^2 = mean within-class pixel variance.
    """
    obs_dim = images.shape[1]
    H = np.zeros((obs_dim, num_classes))
    for c in range(num_classes):
        H[:, c] = images[labels == c].mean(axis=0)
    residuals = images - H[:, labels].T          # (N, 784)
    sigma2 = (residuals ** 2).mean()
    return H, sigma2


def estimate_A_least_squares(seq_labels, num_classes):
    """
    Estimate transition matrix A by Frobenius least squares.

    Stack all training transitions as one-hot rows Z_curr, Z_next ∈ R^{M×C}
    and solve
        min_A ||Z_curr A - Z_next||_F^2
    via numpy.linalg.lstsq(Z_curr, Z_next), which implements the normal-equation
    solution (minimum Frobenius norm residual).

    If state i never appears as a transition origin, row i of A is not identified;
    those rows are set to uniform 1/C.

    seq_labels: list/array of sequences, each shape (T,) integer labels in [0, C).
    """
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
    """
    Full process noise covariance Q (C×C) from training label transitions.

    One-hot z_t; predicted next mean A.T @ z_t (A[i,j] = P(next=j | current=i)).
    Residual r = z_{t+1} - A.T @ z_t. Q = Cov(r) over all consecutive pairs.

    seq_labels: (N, T) int
    A:          (C, C)
    """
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
    """
    Kalman filter on one sequence.

    Uses Woodbury / information form so each step only solves C×C systems:
      K = P H^T (H P H^T + sigma^2 I)^{-1}
        = (P^{-1} + (1/sigma^2) H^T H)^{-1} H^T / sigma^2
    Precompute H^T H once (C,C). No 784×784 inverse.

    images_seq: (T, 784)
    """
    T = images_seq.shape[0]
    C = A.shape[0]
    I_c = np.eye(C)
    inv_sigma2 = 1.0 / sigma2
    HtH = H.T @ H

    x, P = x0.copy(), P0.copy()
    states = np.zeros((T, C))

    for t in range(T):
        # Must match estimate_Q_full: pred_next = A.T @ z for one-hot z.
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
