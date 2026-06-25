"""
HMM-T style temporal refinement for MIT-BIH AAMI beat sequences.

Pipeline
--------
1. CNN (CNN1DClassifier, 500 epochs) → discrete observation  ô_t = argmax softmax(beat)
2. Emission  O (5×5): row-normalised confusion matrix of the CNN on *test* data
             O[c, k] = P(ô = k | true class = c)
3. Transition A (5×5): empirical matrix stored in the training NPZ
             (computed by dataset_generation.py over all training records)
4. Initial  π: uniform over 5 classes
5. Viterbi decode each record's observation sequence independently

One Viterbi sequence = one patient record (variable length, ~1600-3400 beats).

Outputs
-------
  - Per-class precision / recall / F1
  - Accuracy / Brier / ECE / Coverage  (via utils.compute_and_print_metrics)
  - results/hmmnn_confusion_matrix.png
  - results/hmmnn_classification_result.txt

Usage
-----
    python hmmnn_classifier.py
    python hmmnn_classifier.py --noise-std 0.1
    python hmmnn_classifier.py --model models/ecg_nn_epoch300.pt
"""

import argparse
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nn_train import CNN1DClassifier, CLASS_NAMES, NUM_CLASSES
from utils import add_gaussian_noise, compute_and_print_metrics

DEFAULT_MODEL = os.path.join("models", "ecg_nn_epoch500.pt")
DEFAULT_TRAIN = "dataset/mitbih_train.npz"
DEFAULT_TEST  = "dataset/mitbih_test.npz"


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_path: str, device: torch.device) -> CNN1DClassifier:
    model = CNN1DClassifier(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# ── Data: per-record CNN predictions + emission confusion (single pass) ───────

def get_predictions_and_confusion(
    model: CNN1DClassifier,
    test_npz: str,
    device: torch.device,
    noise_std: float = 0.0,
    batch_size: int = 1024,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int], np.ndarray]:
    """
    Single pass through the test NPZ:
      - Applies per-beat z-score (consistent with MITBIHDataset / nn_train.py)
      - Optionally adds Gaussian noise
      - Collects CNN argmax predictions per record (for Viterbi)
      - Accumulates confusion matrix over all test beats (for emission)

    Returns
    -------
    pred_seqs   list of (N_r,) int64 arrays  — CNN predictions per record
    label_seqs  list of (N_r,) int64 arrays  — ground truth per record
    records     list of int record IDs
    confusion   (NUM_CLASSES, NUM_CLASSES) int64
    """
    d        = np.load(test_npz, allow_pickle=True)
    records  = [int(r) for r in d["records"]]
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    pred_seqs:  list[np.ndarray] = []
    label_seqs: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for rec in records:
            beats  = d[f"beats_{rec}"].astype(np.float32)  # (N_r, 280)
            labels = d[f"labels_{rec}"].astype(np.int64)   # (N_r,)

            # Per-beat z-score  (must match MITBIHDataset)
            mu  = beats.mean(axis=1, keepdims=True)
            sig = beats.std( axis=1, keepdims=True) + 1e-8
            beats = (beats - mu) / sig

            beats_t = torch.from_numpy(beats).unsqueeze(1)  # (N_r, 1, 280)
            rec_preds: list[np.ndarray] = []

            for i in range(0, len(beats_t), batch_size):
                batch = beats_t[i : i + batch_size].to(device)
                if noise_std > 0.0:
                    batch = add_gaussian_noise(batch, noise_std)
                preds_batch = model(batch).argmax(dim=1).cpu().numpy()
                rec_preds.append(preds_batch)
                for true, pred in zip(labels[i : i + len(preds_batch)], preds_batch):
                    confusion[true, pred] += 1

            pred_seqs.append(np.concatenate(rec_preds))
            label_seqs.append(labels)

    return pred_seqs, label_seqs, records, confusion


# ── Transition matrix ─────────────────────────────────────────────────────────

def load_transition_matrix(train_npz: str) -> np.ndarray:
    """Load pre-computed empirical transition matrix from the training NPZ."""
    d = np.load(train_npz, allow_pickle=True)
    return d["T"].astype(np.float64)             # (NUM_CLASSES, NUM_CLASSES)


# ── Emission matrix ───────────────────────────────────────────────────────────

def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Row-normalise to P(CNN_pred=k | true_class=c)."""
    m        = matrix.astype(np.float64)
    row_sums = m.sum(axis=1, keepdims=True)
    np.maximum(row_sums, 1e-12, out=row_sums)
    return m / row_sums


# ── Viterbi ───────────────────────────────────────────────────────────────────

def viterbi(
    obs_seq: np.ndarray,
    log_A:   np.ndarray,
    log_B:   np.ndarray,
    log_pi:  np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Standard Viterbi algorithm.
    log_A[i, j] = log P(next=j | current=i)
    log_B[i, k] = log P(obs=k  | hidden=i)
    """
    T = len(obs_seq)
    C = log_A.shape[0]

    log_delta = np.full((T, C), -np.inf)
    psi       = np.zeros((T, C), dtype=np.int32)

    log_delta[0] = log_pi + log_B[:, obs_seq[0]]
    for t in range(1, T):
        trans       = log_delta[t - 1, :, None] + log_A   # (C, C)
        psi[t]      = trans.argmax(axis=0)
        log_delta[t] = trans.max(axis=0) + log_B[:, obs_seq[t]]

    states       = np.zeros(T, dtype=np.int32)
    states[T - 1] = log_delta[T - 1].argmax()
    for t in range(T - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]

    return states, log_delta


def run_viterbi_sequences(
    obs_seqs: list[np.ndarray],
    records:  list[int],
    A:        np.ndarray,
    emission: np.ndarray,
) -> list[np.ndarray]:
    """Run Viterbi independently on each record's observation sequence."""
    pi     = np.ones(NUM_CLASSES) / NUM_CLASSES
    log_A  = np.log(np.maximum(A,        1e-300))
    log_B  = np.log(np.maximum(emission, 1e-300))
    log_pi = np.log(pi)

    decoded: list[np.ndarray] = []
    for n, (obs, rec) in enumerate(zip(obs_seqs, records)):
        dec, _ = viterbi(obs, log_A, log_B, log_pi)
        decoded.append(dec)
        print(f"  Record {rec:3d}  ({len(obs):,} beats)  decoded  [{n+1}/{len(obs_seqs)}]")

    return decoded


# ── Per-class F1 ──────────────────────────────────────────────────────────────

def print_per_class_f1(
    preds:  np.ndarray,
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

    macro_f1    = float(np.mean([v["f1"] for v in per_class.values()]))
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
    preds:     np.ndarray,
    labels:    np.ndarray,
    save_path: str,
) -> None:
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("HMM-T (CNN1D + Viterbi)  |  Confusion Matrix — MIT-BIH AAMI (test split)",
                 fontsize=13, fontweight="bold")

    panels = [
        (cm,      ".0f", "Counts"),
        (cm_norm, ".2%", "Row-normalised  (Recall per class)"),
    ]
    for ax, (data, fmt, title) in zip(axes, panels):
        vmax = data.max() if data.max() > 0 else 1
        im = ax.imshow(data, interpolation="nearest", cmap="Purples", vmin=0, vmax=vmax)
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
        description="HMM-T: CNN observations + empirical transition + Viterbi decode"
    )
    parser.add_argument("--model",      type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--data",       type=str,   default=DEFAULT_TEST)
    parser.add_argument("--train-data", type=str,   default=DEFAULT_TRAIN)
    parser.add_argument("--batch-size", type=int,   default=1024)
    parser.add_argument("--noise-std",  type=float, default=0,
                        help="Gaussian noise std on z-score normalised beats (0=none).")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    print(f"Model      : {args.model}")
    print(f"noise_std  : {args.noise_std}")
    print("Pipeline   : CNN argmax → emission (test confusion) + A (train NPZ) → Viterbi")

    model = load_model(args.model, device)

    # ── Transition matrix from training NPZ ───────────────────────────────────
    print(f"\nLoading transition matrix from {args.train_data} ...")
    A = load_transition_matrix(args.train_data)
    print(f"A:\n{np.round(A, 4)}")

    # ── CNN predictions + emission confusion (single pass over test) ──────────
    print(f"\nRunning CNN on test records ...")
    pred_seqs, label_seqs, records, confusion = get_predictions_and_confusion(
        model, args.data, device,
        noise_std=args.noise_std, batch_size=args.batch_size,
    )
    total_beats = sum(len(l) for l in label_seqs)
    print(f"Test records  : {records}")
    print(f"Total beats   : {total_beats:,}")

    emission = normalize_rows(confusion)
    print(f"\nCNN confusion (true row, pred col):\n{confusion}")
    print(f"\nEmission O (row-normalised):\n{np.round(emission, 4)}")

    # ── Viterbi decoding ──────────────────────────────────────────────────────
    print("\nRunning Viterbi ...")
    decoded_seqs = run_viterbi_sequences(pred_seqs, records, A, emission)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    all_labels = np.concatenate(label_seqs,  axis=0)
    all_decoded = np.concatenate(decoded_seqs, axis=0)

    # One-hot probabilities over Viterbi output (Bellos convention)
    dec_t   = torch.from_numpy(all_decoded.astype(np.int64))
    lab_t   = torch.from_numpy(all_labels.astype(np.int64))
    hmm_probs = F.one_hot(dec_t, num_classes=NUM_CLASSES).float()

    misclass_counter: Counter = Counter()
    for t, p in zip(all_labels, all_decoded):
        if t != p:
            misclass_counter[(int(t), int(p))] += 1

    # ── Metrics ───────────────────────────────────────────────────────────────
    print("\n── Standard metrics ─────────────────────────────────────────")
    m = compute_and_print_metrics(hmm_probs, lab_t, misclass_counter)

    print("\n── Per-class metrics ────────────────────────────────────────")
    _, macro_f1, weighted_f1 = print_per_class_f1(all_decoded, all_labels)

    os.makedirs("results", exist_ok=True)
    plot_confusion_matrix(
        all_decoded, all_labels,
        os.path.join("results", "hmmnn_confusion_matrix.png"),
    )

    result_path = os.path.join("results", "hmmnn_classification_result.txt")
    with open(result_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name}  noise_std={args.noise_std:.3f}  "
            f"accuracy={m['accuracy']:.4f}  "
            f"macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}  "
            f"brier={m['brier']:.4f}  ece={m['ece']:.4f}  "
            f"coverage_75={m.get('coverage_75', float('nan')):.4f}\n"
        )
    print(f"\nResult appended → {result_path}")


if __name__ == "__main__":
    main()
