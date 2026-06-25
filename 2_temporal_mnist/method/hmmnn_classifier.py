"""
Bellos et al. (2021) Scientific Reports — **HMM-T** style temporal refinement (this repo).

Fixed pipeline (temporal MNIST):
  - Observations: **CNN argmax** per frame.
  - Emission **O**: row-normalized **confusion on test** (default: same path as ``--data``),
    Bellos: CNN **testing** confusion vs ground truth.
  - Transition **T**: **empirical** from **training** label sequences (Bellos uses domain matrix S1).
  - Initial **π**: uniform over classes.
  - Decode: **Viterbi** only.
  - Metrics for ``benchmark_run``: **one-hot Viterbi** labels (Bellos reports IoU; Brier/ECE/coverage are extras).

Does **not** implement HMM-TC (confidence-binned observations).

Usage:
    python hmmnn_classifier.py
    python hmmnn_classifier.py --flip-ratio 0.2
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cvae_train import TemporalMNISTDataset
from nn_train import CNNClassifier
from utils import add_pixel_flip_noise, estimate_transition_matrix, compute_and_print_metrics

DEFAULT_MODEL = os.path.join("models", "nn_epoch1000.pt")
DEFAULT_DATA  = "data/temporal_mnist_test.pt"
DEFAULT_TRAIN = "data/temporal_mnist_train.pt"


def load_model(model_path, class_size, device):
    model = CNNClassifier(class_size=class_size).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def load_sequences(data_path):
    """Load data preserving sequence structure. Returns images (N,T,1,H,W), labels (N,T)."""
    data = torch.load(data_path, map_location="cpu")
    images = data["images"].float()          # (N, T, H, W)
    labels = data["labels"].long()           # (N, T)
    N, T, H, W = images.shape
    images = images.view(N, T, 1, H, W)
    return images, labels


def get_nn_predictions(model, images, device, flip_ratio=0.0, batch_size=1024):
    """CNN discrete observations (N, T) int64."""
    N, T, C_img, H, W = images.shape
    flat = images.view(N * T, C_img, H, W)

    chunks = []
    model.eval()
    with torch.no_grad():
        for i in range(0, N * T, batch_size):
            batch = flat[i:i + batch_size].to(device)
            if flip_ratio > 0.0:
                batch = add_pixel_flip_noise(batch, flip_ratio)
            chunks.append(model(batch).argmax(dim=1).cpu())

    return torch.cat(chunks, dim=0).view(N, T)


def compute_confusion(model, data_path, device, num_classes, flip_ratio=0.0, batch_size=1024):
    """confusion[true][pred]; Bellos HMM-T uses testing confusion."""
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    loader = DataLoader(TemporalMNISTDataset(data_path), batch_size=batch_size,
                        shuffle=False, num_workers=1)
    model.eval()
    with torch.no_grad():
        for data, labels in loader:
            data = data.to(device)
            if flip_ratio > 0.0:
                data = add_pixel_flip_noise(data, flip_ratio)
            preds = model(data).argmax(dim=1).cpu().numpy()
            for true, pred in zip(labels.numpy(), preds):
                confusion[true][pred] += 1
    return confusion


def normalize_rows(matrix):
    """Row-normalize to P(CNN pred col | hidden row)."""
    m = matrix.astype(np.float64)
    row_sums = m.sum(axis=1, keepdims=True)
    np.maximum(row_sums, 1e-12, out=row_sums)
    return m / row_sums


def viterbi(obs_seq, log_A, log_B, log_pi):
    """log_A[i,j]=log P(j|i), log_B[i,k]=log P(obs=k|hidden=i)."""
    T = len(obs_seq)
    N = log_A.shape[0]

    log_delta = np.full((T, N), -np.inf)
    psi = np.zeros((T, N), dtype=np.int32)

    log_delta[0] = log_pi + log_B[:, obs_seq[0]]

    for t in range(1, T):
        trans = log_delta[t - 1, :, None] + log_A          # (N, N)
        psi[t] = trans.argmax(axis=0)
        log_delta[t] = trans.max(axis=0) + log_B[:, obs_seq[t]]

    states = np.zeros(T, dtype=np.int32)
    states[T - 1] = np.argmax(log_delta[T - 1])
    for t in range(T - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]

    return states, log_delta


def run_viterbi_sequences(obs_seqs, A_np, emission_np, num_classes):
    pi = np.ones(num_classes) / num_classes
    log_A = np.log(np.maximum(A_np, 1e-300))
    log_B = np.log(np.maximum(emission_np, 1e-300))
    log_pi = np.log(pi)

    Nseq = obs_seqs.shape[0]
    decoded = np.zeros_like(obs_seqs, dtype=np.int32)
    for n in range(Nseq):
        decoded[n], _ = viterbi(obs_seqs[n], log_A, log_B, log_pi)
        print(f"  Sequence {n + 1}/{Nseq} Viterbi decoded.")

    return decoded


def main():
    parser = argparse.ArgumentParser(
        description="HMM-T: test emission, empirical T from train, Viterbi, one-hot metrics")
    parser.add_argument("--model",      type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--class-size", type=int,   default=4)
    parser.add_argument("--data",       type=str,   default=DEFAULT_DATA,
                        help="Test .pt: CNN observations + labels for eval")
    parser.add_argument("--train-data", type=str,   default=DEFAULT_TRAIN,
                        help="Train .pt: transition counts only")
    parser.add_argument("--emission-data", type=str, default=None,
                        help="Confusion dataset .pt (default: same as --data)")
    parser.add_argument("--batch-size", type=int,   default=1024)
    parser.add_argument("--flip-ratio", type=float, default=0.2)
    parser.add_argument("--n-seq", type=int, default=None,
                        help="Training sequences for T (None = all)")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    emission_path = args.emission_data if args.emission_data is not None else args.data

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model:  {args.model}")
    print(f"flip_ratio={args.flip_ratio}")
    print(f"HMM-T: emission={emission_path}  T=empirical(train)  decode=Viterbi  metrics=one-hot")

    model = load_model(args.model, args.class_size, device)

    images, labels = load_sequences(args.data)
    N, T = labels.shape
    print(f"Test sequences: N={N}  T={T}  total_frames={N * T}")

    n_seq_str = str(args.n_seq) if args.n_seq is not None else "all"
    print(f"\nTransition T from training label sequences (n_seq={n_seq_str})...")
    A = estimate_transition_matrix(args.train_data, args.class_size, n_seq=args.n_seq)
    print(f"T:\n{np.round(A, 4)}")

    flat_labels = torch.tensor(labels.numpy().ravel(), dtype=torch.long)

    print("\n--- CNN observations on test ---")
    nn_preds = get_nn_predictions(model, images, device,
                                  flip_ratio=args.flip_ratio,
                                  batch_size=args.batch_size)

    print(f"\nEmission confusion (testing) from: {emission_path}")
    confusion = compute_confusion(
        model, emission_path, device, args.class_size,
        flip_ratio=args.flip_ratio, batch_size=args.batch_size,
    )
    print(f"Confusion (true row, pred col):\n{confusion}")

    emission = normalize_rows(confusion)
    print(f"Emission O (row-normalized):\n{np.round(emission, 4)}")

    print("\n--- Viterbi refinement ---")
    decoded = run_viterbi_sequences(nn_preds.numpy(), A, emission, args.class_size)

    dec_flat = torch.tensor(decoded.ravel(), dtype=torch.long)
    hmm_probs = F.one_hot(dec_flat, num_classes=args.class_size).float()
    print("\nMetrics: one-hot Viterbi (Bellos uses IoU; Brier/ECE/coverage are pipeline extras).")

    m = compute_and_print_metrics(hmm_probs, flat_labels)
    v_acc = (dec_flat == flat_labels).float().mean().item()
    print(f"Viterbi accuracy: {v_acc:.4f}")

    print(f"\n=== Summary (HMM-T) ===")
    print(f"accuracy: {m['accuracy']:.4f}")

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "hmmnn_classification_result.txt")
    with open(out_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name} flip_ratio={args.flip_ratio:.3f} "
            f"emission_data={os.path.basename(emission_path)} "
            f"accuracy={m['accuracy']:.4f} coverage_75={m['coverage_75']:.4f} "
            f"brier={m['brier']:.4f} ece={m['ece']:.4f}\n"
        )
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
