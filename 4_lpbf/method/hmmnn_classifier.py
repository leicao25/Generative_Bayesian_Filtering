"""
HMM-T temporal refinement on LPBF sequences using a trained 3D CNN (nn_train).

Pipeline:
  - Observations: Binary3DCNN argmax per frame (threshold on sigmoid logit).
  - Emission O: row-normalized confusion on test frames (default: test sample_ids).
  - Transition T: empirical from training label sequences (sample_id 1–65).
  - Decode: Viterbi.
  - Metrics: one-hot Viterbi labels + accuracy / Brier / ECE / coverage_75.

Same sample_id = one temporal sequence (sorted by start_frame).

Usage:
    python hmmnn_classifier.py
    python hmmnn_classifier.py --noise-amplitude 0.1
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cvae_train import set_seed
from nn_train import Binary3DCNN, NIRDataset
from utils import (
    DEFAULT_TEST_SAMPLE_IDS,
    add_gaussian_noise,
    compute_and_print_metrics,
    estimate_transition_matrix_from_sequences,
    parse_sample_ids,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HMM-T on LPBF: CNN observations + empirical T + Viterbi",
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--model-path", type=Path, default=Path("outputs/nn_train/final_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hmmnn_classifier"))
    parser.add_argument("--train-min-sample-id", type=int, default=1)
    parser.add_argument("--train-max-sample-id", type=int, default=65)
    parser.add_argument(
        "--sample-ids",
        type=str,
        default=DEFAULT_TEST_SAMPLE_IDS,
        help=f"Comma-separated test sample_id list (default: {DEFAULT_TEST_SAMPLE_IDS})",
    )
    parser.add_argument(
        "--emission-sample-ids",
        type=str,
        default=None,
        help="Frames for emission confusion (default: same as --sample-ids)",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--noise-amplitude",
        type=float,
        default=0.07,
        help="Gaussian noise std on volumes before CNN",
    )
    return parser.parse_args()


def load_model(model_path: Path, device: torch.device) -> tuple[Binary3DCNN, dict]:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = Binary3DCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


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
    buckets: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for idx, info in enumerate(infos):
        sid_int = int(str(info["sample_id"]))
        if sample_id_set is not None and sid_int not in sample_id_set:
            continue
        start_frame = int(info.get("start_frame", idx))
        buckets[str(info["sample_id"])].append((start_frame, idx))

    volume_seqs: list[np.ndarray] = []
    label_seqs: list[np.ndarray] = []
    sample_ids: list[str] = []

    for sid in sorted(buckets.keys(), key=lambda s: int(s)):
        ordered = sorted(buckets[sid], key=lambda item: item[0])
        indices = [idx for _, idx in ordered]
        volume_seqs.append(x[indices].astype(np.float32))
        label_seqs.append(y[indices].astype(np.int64))
        sample_ids.append(sid)

    if not volume_seqs:
        raise ValueError("No sequences found for the given sample_id filter.")

    return volume_seqs, label_seqs, sample_ids


def predict_frames(
    model: Binary3DCNN,
    volumes: np.ndarray,
    mean: float,
    std: float,
    device: torch.device,
    threshold: float,
    noise_amplitude: float,
    batch_size: int,
) -> np.ndarray:
    """volumes: (T, D, H, W) -> predictions (T,) int64."""
    tensor = torch.from_numpy(((volumes - mean) / std).astype(np.float32)).unsqueeze(1)
    preds: list[torch.Tensor] = []

    model.eval()
    with torch.no_grad():
        for start in range(0, tensor.size(0), batch_size):
            batch = tensor[start : start + batch_size].to(device, non_blocking=True)
            if noise_amplitude > 0.0:
                batch = add_gaussian_noise(batch, noise_amplitude)
            logits = model(batch)
            pred = (torch.sigmoid(logits) >= threshold).long()
            preds.append(pred.cpu())

    return torch.cat(preds, dim=0).numpy()


def get_nn_predictions(
    model: Binary3DCNN,
    volume_seqs: list[np.ndarray],
    mean: float,
    std: float,
    device: torch.device,
    threshold: float,
    noise_amplitude: float,
    batch_size: int,
) -> np.ndarray:
    pred_seqs = [
        predict_frames(model, vol, mean, std, device, threshold, noise_amplitude, batch_size)
        for vol in volume_seqs
    ]
    max_len = max(len(seq) for seq in pred_seqs)
    padded = np.zeros((len(pred_seqs), max_len), dtype=np.int64)
    for idx, seq in enumerate(pred_seqs):
        padded[idx, : len(seq)] = seq
    return padded


def compute_confusion_from_frames(
    model: Binary3DCNN,
    x: np.ndarray,
    y: np.ndarray,
    indices: list[int],
    mean: float,
    std: float,
    device: torch.device,
    threshold: float,
    noise_amplitude: float,
    batch_size: int,
    num_classes: int,
) -> np.ndarray:
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    dataset = NIRDataset(x[indices], y[indices], mean=mean, std=std)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    with torch.no_grad():
        for data, labels in loader:
            data = data.to(device, non_blocking=True)
            if noise_amplitude > 0.0:
                data = add_gaussian_noise(data, noise_amplitude)
            logits = model(data)
            preds = (torch.sigmoid(logits) >= threshold).long().cpu().numpy()
            for true, pred in zip(labels.numpy().astype(int), preds):
                confusion[true, pred] += 1

    return confusion


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    m = matrix.astype(np.float64)
    row_sums = m.sum(axis=1, keepdims=True)
    np.maximum(row_sums, 1e-12, out=row_sums)
    return m / row_sums


def viterbi(obs_seq: np.ndarray, log_A: np.ndarray, log_B: np.ndarray, log_pi: np.ndarray) -> np.ndarray:
    time_steps = len(obs_seq)
    num_states = log_A.shape[0]

    log_delta = np.full((time_steps, num_states), -np.inf)
    psi = np.zeros((time_steps, num_states), dtype=np.int32)

    log_delta[0] = log_pi + log_B[:, obs_seq[0]]

    for t in range(1, time_steps):
        trans = log_delta[t - 1, :, None] + log_A
        psi[t] = trans.argmax(axis=0)
        log_delta[t] = trans.max(axis=0) + log_B[:, obs_seq[t]]

    states = np.zeros(time_steps, dtype=np.int32)
    states[time_steps - 1] = int(np.argmax(log_delta[time_steps - 1]))
    for t in range(time_steps - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]

    return states


def run_viterbi_sequences(
    obs_seqs: np.ndarray,
    seq_lengths: list[int],
    transition: np.ndarray,
    emission: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    log_pi = np.log(np.ones(num_classes) / num_classes)
    log_A = np.log(np.maximum(transition, 1e-300))
    log_B = np.log(np.maximum(emission, 1e-300))

    decoded = np.zeros_like(obs_seqs, dtype=np.int32)
    for n, length in enumerate(seq_lengths):
        decoded[n, :length] = viterbi(obs_seqs[n, :length], log_A, log_B, log_pi)
        print(f"  Sequence {n + 1}/{len(seq_lengths)} sample_id length={length} Viterbi decoded.")

    return decoded


def collect_frame_indices(infos: list[dict], sample_id_set: set[int]) -> list[int]:
    return [idx for idx, info in enumerate(infos) if int(str(info["sample_id"])) in sample_id_set]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.model_path.is_file():
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    test_ids = parse_sample_ids(args.sample_ids)
    emission_ids = parse_sample_ids(args.emission_sample_ids or args.sample_ids)
    train_id_set = set(range(args.train_min_sample_id, args.train_max_sample_id + 1))
    num_classes = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.model_path, device)
    mean = float(checkpoint["mean"])
    std = float(checkpoint["std"])
    threshold = float(checkpoint.get("threshold", 0.5))

    x, y, infos = load_dataset_arrays(args.dataset_dir)

    print(f"Device: {device}")
    print(f"Model:  {args.model_path}")
    print(f"noise_amplitude={args.noise_amplitude}  threshold={threshold}")
    print(f"HMM-T: T=empirical(train)  emission=test confusion  decode=Viterbi")

    train_volumes, train_labels, train_sids = group_sequences_by_sample_id(
        x, y, infos, sample_id_set=train_id_set,
    )
    test_volumes, test_labels, test_sids = group_sequences_by_sample_id(
        x, y, infos, sample_id_set=test_ids,
    )

    print(f"\nTransition T from training sequences (n={len(train_labels)})...")
    transition = estimate_transition_matrix_from_sequences(train_labels, num_classes)
    print(f"T:\n{np.round(transition, 4)}")

    seq_lengths = [len(seq) for seq in test_labels]
    total_test_frames = sum(seq_lengths)
    print(f"Test sequences: n={len(test_volumes)}  total_frames={total_test_frames}")

    print("\n--- CNN observations on test ---")
    nn_preds = get_nn_predictions(
        model,
        test_volumes,
        mean,
        std,
        device,
        threshold,
        args.noise_amplitude,
        args.batch_size,
    )

    cnn_flat_preds = []
    flat_labels = []
    for length, pred_row, label_row in zip(seq_lengths, nn_preds, test_labels):
        cnn_flat_preds.append(pred_row[:length])
        flat_labels.append(label_row[:length])
    cnn_flat_preds = np.concatenate(cnn_flat_preds)
    flat_labels = np.concatenate(flat_labels)
    cnn_acc = float((cnn_flat_preds == flat_labels).mean())
    print(f"CNN-only accuracy (test frames): {cnn_acc:.4f}")

    emission_indices = collect_frame_indices(infos, emission_ids)
    print(f"\nEmission confusion from {len(emission_indices)} frames (sample_ids={args.emission_sample_ids or args.sample_ids})")
    confusion = compute_confusion_from_frames(
        model,
        x,
        y,
        emission_indices,
        mean,
        std,
        device,
        threshold,
        args.noise_amplitude,
        args.batch_size,
        num_classes,
    )
    print(f"Confusion (true row, pred col):\n{confusion}")

    emission = normalize_rows(confusion)
    print(f"Emission O (row-normalized):\n{np.round(emission, 4)}")

    print("\n--- Viterbi refinement ---")
    decoded = run_viterbi_sequences(nn_preds, seq_lengths, transition, emission, num_classes)

    dec_parts = [decoded[n, :length] for n, length in enumerate(seq_lengths)]
    dec_flat = torch.tensor(np.concatenate(dec_parts), dtype=torch.long)
    flat_labels_tensor = torch.tensor(flat_labels, dtype=torch.long)
    hmm_probs = F.one_hot(dec_flat, num_classes=num_classes).float()

    print("\nMetrics: one-hot Viterbi")
    metrics = compute_and_print_metrics(hmm_probs, flat_labels_tensor)
    viterbi_acc = float((dec_flat == flat_labels_tensor).float().mean().item())
    print(f"Viterbi accuracy: {viterbi_acc:.4f}")

    result = {
        "model_path": str(args.model_path),
        "train_sample_id_range": [args.train_min_sample_id, args.train_max_sample_id],
        "test_sample_ids": args.sample_ids,
        "emission_sample_ids": args.emission_sample_ids or args.sample_ids,
        "noise_amplitude": args.noise_amplitude,
        "threshold": threshold,
        "cnn_only_accuracy": cnn_acc,
        "viterbi_accuracy": viterbi_acc,
        "transition": transition.tolist(),
        "emission": emission.tolist(),
        "confusion": confusion.tolist(),
        **metrics,
    }

    with open(args.output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "hmmnn_classification_result.txt"
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write(
            f"model={args.model_path.name} noise_amplitude={args.noise_amplitude:.4f} "
            f"cnn_acc={cnn_acc:.4f} viterbi_acc={viterbi_acc:.4f} "
            f"accuracy={metrics['accuracy']:.4f} coverage_75={metrics['coverage_75']:.4f} "
            f"brier={metrics['brier']:.4f} ece={metrics['ece']:.4f} "
            f"sample_ids={args.sample_ids}\n"
        )

    print(f"\nMetrics saved to {args.output_dir / 'test_metrics.json'}")
    print(f"Summary appended to {summary_path}")


if __name__ == "__main__":
    main()
