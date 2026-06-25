"""
Kalman filter classifier for MIT-BIH AAMI beat sequences — no neural network.

Each ECG beat is a 280-sample z-score-normalised observation  y_t ∈ ℝ^280.
The hidden state x_t ∈ ℝ^5 is a class-belief vector (one entry per AAMI class).

State-space model
-----------------
  x_t = A^T x_{t-1} + w_t      w ~ N(0, Q)      (Markov class dynamics)
  y_t = H  x_t       + v_t      v ~ N(0, σ² I)   (beat observation)

Parameters estimated from training records only
-----------------------------------------------
  H  (280×5)  class-conditional mean beats      — one column per AAMI class
  σ²          mean within-class beat variance
  A  (5×5)    transition matrix via LS:  min‖Z_curr A − Z_next‖_F
  Q  (5×5)    process noise:  Cov(z_{t+1} − A^T z_t) over all train transitions

Efficient Kalman update (Woodbury / information form)
-----------------------------------------------------
  K = (P⁻¹ + (1/σ²) HᵀH)⁻¹ Hᵀ / σ²     (only 5×5 inverses, no 280×280)

One Kalman sequence = one patient record.

Usage
-----
    python kalman.py
    python kalman.py --noise-std 0.1
"""

import argparse
import os
from collections import Counter

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import add_gaussian_noise, compute_and_print_metrics

CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']
NUM_CLASSES  = 5

DEFAULT_TRAIN = "dataset/mitbih_train.npz"
DEFAULT_TEST  = "dataset/mitbih_test.npz"


# ── Data loading ──────────────────────────────────────────────────────────────

def load_npz_sequences(
    npz_path: str,
    noise_std: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list, list, list]:
    """
    Load beats/labels from a mitbih_*.npz file.

    Applies per-beat z-score normalisation (consistent with MITBIHDataset).
    Optionally adds Gaussian noise (use only on test data, not training).

    Returns
    -------
    flat_beats   (N_total, 280) float32   all beats concatenated
    flat_labels  (N_total,)     int64
    seq_beats    list of (N_r, 280) arrays — one per record (time order)
    seq_labels   list of (N_r,)     arrays — one per record
    records      list of int record IDs
    """
    d = np.load(npz_path, allow_pickle=True)
    records: list[int] = [int(r) for r in d["records"]]

    seq_beats:  list[np.ndarray] = []
    seq_labels: list[np.ndarray] = []

    for rec in records:
        beats  = d[f"beats_{rec}"].astype(np.float32)   # (N_r, 280)
        labels = d[f"labels_{rec}"].astype(np.int64)    # (N_r,)

        # Per-beat z-score
        mu  = beats.mean(axis=1, keepdims=True)
        sig = beats.std( axis=1, keepdims=True) + 1e-8
        beats = (beats - mu) / sig

        if noise_std > 0.0:
            noise = np.random.randn(*beats.shape).astype(np.float32) * noise_std
            beats = beats + noise

        seq_beats.append(beats)
        seq_labels.append(labels)

    flat_beats  = np.concatenate(seq_beats,  axis=0)
    flat_labels = np.concatenate(seq_labels, axis=0)
    return flat_beats, flat_labels, seq_beats, seq_labels, records


# ── Parameter estimation ──────────────────────────────────────────────────────

def estimate_H_and_sigma2(
    flat_beats: np.ndarray,
    flat_labels: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, float]:
    """
    H (280 × num_classes): class-conditional mean beats (one column per class).
    σ²: mean within-class beat variance (scalar observation noise).
    """
    obs_dim = flat_beats.shape[1]
    H = np.zeros((obs_dim, num_classes), dtype=np.float64)
    for c in range(num_classes):
        mask = flat_labels == c
        if mask.any():
            H[:, c] = flat_beats[mask].mean(axis=0)
    residuals = flat_beats - H[:, flat_labels].T          # (N, 280)
    sigma2 = float((residuals ** 2).mean())
    return H, sigma2


def estimate_A_least_squares(
    seq_labels: list[np.ndarray],
    num_classes: int,
) -> np.ndarray:
    """
    Estimate A (num_classes × num_classes) via Frobenius least squares.

    Stack all consecutive-beat pairs as one-hot rows Z_curr, Z_next
    and solve  min_A ‖Z_curr A − Z_next‖_F  (normal-equation solution).
    Rows for states that never appear as a transition origin → uniform 1/C.
    """
    rows_curr, rows_next = [], []
    for seq in seq_labels:
        s = np.asarray(seq, dtype=np.int64)
        for t in range(len(s) - 1):
            zc = np.zeros(num_classes, dtype=np.float64)
            zn = np.zeros(num_classes, dtype=np.float64)
            zc[int(s[t])]     = 1.0
            zn[int(s[t + 1])] = 1.0
            rows_curr.append(zc)
            rows_next.append(zn)

    if not rows_curr:
        return np.ones((num_classes, num_classes)) / num_classes

    Z_curr = np.stack(rows_curr)
    Z_next = np.stack(rows_next)
    A, *_ = np.linalg.lstsq(Z_curr, Z_next, rcond=None)

    unobserved = Z_curr.sum(axis=0) == 0
    A[unobserved] = 1.0 / num_classes
    return A


def estimate_Q_full(
    seq_labels: list[np.ndarray],
    A: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Process noise covariance Q (C×C) from training label-transition residuals.

    Residual r = z_{t+1} − A^T z_t  where z_t is the one-hot of the true label.
    Q = Cov(r) over all consecutive pairs, symmetrised and ridge-regularised.
    """
    C = A.shape[0]
    residuals = []
    for seq in seq_labels:
        for t in range(len(seq) - 1):
            z  = np.zeros(C); z[int(seq[t])]     = 1.0
            zn = np.zeros(C); zn[int(seq[t + 1])] = 1.0
            residuals.append(zn - A.T @ z)

    if len(residuals) < 2:
        return np.eye(C) * eps

    R = np.stack(residuals)
    Q = np.cov(R, rowvar=False)
    Q = np.atleast_2d(Q)
    Q = (Q + Q.T) / 2.0 + eps * np.eye(C)
    return Q


# ── Kalman filter ─────────────────────────────────────────────────────────────

def kalman_filter_sequence(
    beats_seq: np.ndarray,
    A: np.ndarray,
    H: np.ndarray,
    sigma2: float,
    Q: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
    ridge: float = 1e-10,
) -> np.ndarray:
    """
    Run Kalman filter on one record's beat sequence.

    Uses the Woodbury / information form so each step only inverts a C×C matrix:
      K = (P⁻¹ + (1/σ²) HᵀH)⁻¹ Hᵀ / σ²

    beats_seq : (T, 280)
    Returns   : (T, C)   raw state vectors (before softmax)
    """
    T = beats_seq.shape[0]
    C = A.shape[0]
    I_c       = np.eye(C)
    inv_sigma2 = 1.0 / sigma2
    HtH        = H.T @ H                       # (C, C) — precomputed once

    x, P   = x0.copy(), P0.copy()
    states = np.zeros((T, C))

    for t in range(T):
        x_prior = A.T @ x
        P_prior = A.T @ P @ A + Q

        P_inv = np.linalg.inv(P_prior + ridge * I_c)
        M     = P_inv + inv_sigma2 * HtH
        K     = inv_sigma2 * np.linalg.solve(M, H.T)   # (C, 280)

        innov = beats_seq[t] - H @ x_prior
        x = x_prior + K @ innov
        P = (I_c - K @ H) @ P_prior

        states[t] = x

    return states                               # (T, C)


# ── Per-class F1 ──────────────────────────────────────────────────────────────

def print_per_class_f1(
    preds: np.ndarray,
    labels: np.ndarray,
) -> tuple[dict, float, float]:
    n = len(labels)
    per_class: dict[str, dict] = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = int(((preds == i) & (labels == i)).sum())
        fp = int(((preds == i) & (labels != i)).sum())
        fn = int(((preds != i) & (labels == i)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        per_class[name] = dict(precision=precision, recall=recall, f1=f1,
                               support=int((labels == i).sum()))

    macro_f1    = float(np.mean([v["f1"]      for v in per_class.values()]))
    weighted_f1 = float(sum(v["f1"] * v["support"] for v in per_class.values()) / n)

    print(f"\n{'Class':<6}{'Precision':>12}{'Recall':>10}{'F1':>10}{'Support':>12}")
    print("-" * 52)
    for name, v in per_class.items():
        print(f"  {name:<4}{v['precision']:>12.4f}{v['recall']:>10.4f}"
              f"{v['f1']:>10.4f}{v['support']:>12,}")
    print(f"\n  Macro    F1 : {macro_f1:.4f}")
    print(f"  Weighted F1 : {weighted_f1:.4f}")
    return per_class, macro_f1, weighted_f1


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    preds: np.ndarray,
    labels: np.ndarray,
    save_path: str,
) -> None:
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Kalman Filter  |  Confusion Matrix — MIT-BIH AAMI (test split)",
                 fontsize=13, fontweight="bold")

    panels = [
        (cm,      ".0f", "Counts"),
        (cm_norm, ".2%", "Row-normalised  (Recall per class)"),
    ]
    for ax, (data, fmt, title) in zip(axes, panels):
        vmax = data.max() if data.max() > 0 else 1
        im = ax.imshow(data, interpolation="nearest", cmap="Greens", vmin=0, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(CLASS_NAMES, fontsize=11)
        ax.set_yticklabels(CLASS_NAMES, fontsize=11)
        ax.set_xlabel("Predicted label", fontsize=11)
        ax.set_ylabel("True label",      fontsize=11)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        thresh = vmax / 2.0
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, format(data[i, j], fmt),
                        ha="center", va="center", fontsize=9,
                        color="white" if data[i, j] > thresh else "black")

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Confusion matrix saved → {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kalman filter classifier (no NN) — all parameters from training data"
    )
    parser.add_argument("--train-data", type=str,   default=DEFAULT_TRAIN)
    parser.add_argument("--data",       type=str,   default=DEFAULT_TEST)
    parser.add_argument("--noise-std",  type=float, default=0.4,
                        help="Gaussian noise std on z-score normalised test beats (0=none).")
    parser.add_argument("--ridge",      type=float, default=1e-10,
                        help="Ridge added to P_prior before inversion (numerical stability).")
    args = parser.parse_args()

    # ── Estimate all parameters from training data (always clean) ─────────────
    print("Loading training data ...")
    flat_beats, flat_labels, _, seq_labels, train_records = load_npz_sequences(
        args.train_data, noise_std=0.0
    )
    print(f"  Train records : {train_records}")
    print(f"  Total beats   : {len(flat_labels):,}")

    print("\nEstimating parameters ...")
    H, sigma2 = estimate_H_and_sigma2(flat_beats, flat_labels, NUM_CLASSES)
    A         = estimate_A_least_squares(seq_labels, NUM_CLASSES)
    Q         = estimate_Q_full(seq_labels, A)

    print(f"  H shape : {H.shape}   σ² = {sigma2:.6f}")
    print(f"  A (estimated):\n{np.round(A, 4)}")
    print(f"  Q (estimated):\n{np.round(Q, 6)}")

    # ── Load test sequences ───────────────────────────────────────────────────
    print("\nLoading test data ...")
    _, _, seq_beats_test, seq_labels_test, test_records = load_npz_sequences(
        args.data, noise_std=args.noise_std
    )
    print(f"  Test records  : {test_records}")
    if args.noise_std > 0:
        print(f"  Noise std     : {args.noise_std}")

    # ── Run Kalman filter (one sequence per record) ───────────────────────────
    x0 = np.ones(NUM_CLASSES,  dtype=np.float64) / NUM_CLASSES
    P0 = np.eye(NUM_CLASSES,   dtype=np.float64) * 0.1

    all_states_list:  list[np.ndarray] = []
    all_labels_list:  list[np.ndarray] = []

    print("\nRunning Kalman filter ...")
    for idx, (rec, beats_seq, labels_seq) in enumerate(
        zip(test_records, seq_beats_test, seq_labels_test)
    ):
        states = kalman_filter_sequence(
            beats_seq, A, H, sigma2, Q, x0, P0, ridge=args.ridge
        )
        all_states_list.append(states)
        all_labels_list.append(labels_seq)
        print(f"  Record {rec:3d}  ({len(labels_seq):,} beats)  done  [{idx+1}/{len(test_records)}]")

    # ── Aggregate and compute metrics ─────────────────────────────────────────
    all_states_np = np.concatenate(all_states_list, axis=0)    # (N_total, 5)
    all_labels_np = np.concatenate(all_labels_list, axis=0)    # (N_total,)

    all_probs  = torch.softmax(torch.tensor(all_states_np, dtype=torch.float32), dim=1)
    all_labels = torch.tensor(all_labels_np, dtype=torch.long)
    all_preds  = all_probs.argmax(dim=1).numpy()

    misclass_counter: Counter = Counter()
    for t, p in zip(all_labels_np, all_preds):
        if t != p:
            misclass_counter[(int(t), int(p))] += 1

    print("\n── Standard metrics ─────────────────────────────────────────")
    m = compute_and_print_metrics(all_probs, all_labels, misclass_counter)

    print("\n── Per-class metrics ────────────────────────────────────────")
    _, macro_f1, weighted_f1 = print_per_class_f1(all_preds, all_labels_np)

    os.makedirs("results", exist_ok=True)
    plot_confusion_matrix(
        all_preds, all_labels_np,
        os.path.join("results", "kalman_confusion_matrix.png"),
    )

    result_path = os.path.join("results", "kalman_classification_result.txt")
    with open(result_path, "a") as f:
        f.write(
            f"noise_std={args.noise_std:.3f}  "
            f"accuracy={m['accuracy']:.4f}  "
            f"macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}  "
            f"brier={m['brier']:.4f}  ece={m['ece']:.4f}  "
            f"coverage_75={m.get('coverage_75', float('nan')):.4f}\n"
        )
    print(f"\nResult appended → {result_path}")


if __name__ == "__main__":
    main()
