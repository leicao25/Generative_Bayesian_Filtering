"""
Generative Bayesian Filter (GBF) classifier for LPBF.

Combines CVAE observation update (cvae_classifier.py) with a Bayesian filter
using an empirical transition matrix A from training label sequences.

Per sample_id sequence (sorted by start_frame), at each frame t:
  1. Predict prior:   c_prior = normalize(c_{t-1} @ A)
  2. CVAE update:     optimize pseudolabels from log(c_prior) with prior regularization
  3. Posterior:       c_t = mean softmax over n_sample particles

Usage:
    python gbf_classifier.py
    python gbf_classifier.py --noise-amplitude 0.1
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.nn import functional as F

from cvae_train import ConditionalVAE, set_seed
from utils import (
    DEFAULT_TEST_SAMPLE_IDS,
    add_gaussian_noise,
    compute_and_print_metrics,
    estimate_transition_matrix_from_sequences,
    parse_sample_ids,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GBF on LPBF: CVAE observation update + empirical transition matrix",
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--model-path", type=Path, default=Path("outputs/cvae_train/final_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gbf_classifier"))
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--train-min-sample-id", type=int, default=1)
    parser.add_argument("--train-max-sample-id", type=int, default=65)
    parser.add_argument(
        "--sample-ids",
        type=str,
        default=DEFAULT_TEST_SAMPLE_IDS,
        help=f"Comma-separated test sample_id list (default: {DEFAULT_TEST_SAMPLE_IDS})",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-sample", type=int, default=5)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--infer-lr", type=float, default=5e-3)
    parser.add_argument(
        "--decay-base",
        type=float,
        default=0.92,
        help="Per-step multiplier on SGLD scale: infer_lr * decay_base**step",
    )
    parser.add_argument("--z-prior-lambda", type=float, default=0.5)
    parser.add_argument(
        "--prior-lambda",
        type=float,
        default=0.001,
        help="Weight on soft cross-entropy toward transition prior c_prior",
    )
    parser.add_argument(
        "--noise-amplitude",
        type=float,
        default=0.0,
        help="Gaussian noise std on volumes; z/prior weights scale as (1 + amplitude^2)",
    )
    return parser.parse_args()


def log_message(message: str, log_path: Path | None = None) -> None:
    print(message)
    if log_path is not None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")
            f.flush()


def load_model(model_path: Path, device: torch.device) -> tuple[ConditionalVAE, dict]:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = ConditionalVAE(
        input_channels=checkpoint["input_channels"],
        num_classes=checkpoint["num_classes"],
        latent_dim=checkpoint["latent_dim"],
        input_size=tuple(checkpoint["input_size"]),
    ).to(device)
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


def bayesian_predict(A: torch.Tensor, c_prev: torch.Tensor) -> torch.Tensor:
    """c_prior = normalize(c_prev @ A).  A: (C,C), c_prev: (N,C)."""
    c_prior = c_prev @ A
    c_prior = c_prior.clamp_min(0)
    c_prior = c_prior / c_prior.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return c_prior


def cvae_update(
    model: ConditionalVAE,
    obs: torch.Tensor,
    c_prior: torch.Tensor,
    n_sample: int,
    steps: int,
    infer_lr: float,
    decay_base: float,
    z_prior_lambda: float,
    prior_lambda: float,
    noise_amplitude: float,
) -> torch.Tensor:
    """
    CVAE belief update with transition prior regularization.

    obs:     (N, D, H, W) normalized volumes
    c_prior: (N, C)
    Returns: (N, C) posterior probabilities
    """
    batch_size = obs.size(0)
    num_classes = model.num_classes
    device = obs.device

    repeated_obs = obs.repeat_interleave(n_sample, dim=0)
    repeated_prior = c_prior.repeat_interleave(n_sample, dim=0).detach()

    log_prior = torch.log(repeated_prior.clamp_min(1e-8))
    pseudolabel_logits = log_prior.detach().clone().requires_grad_(True)

    with torch.no_grad():
        init_c = F.softmax(pseudolabel_logits, dim=1)
        mu_z, logvar_z = model.encode(repeated_obs, init_c)
        z_init = mu_z + torch.exp(0.5 * logvar_z) * torch.randn_like(mu_z)
    z = z_init.detach().requires_grad_(True)

    optimizer = optim.AdamW([pseudolabel_logits, z], lr=infer_lr)
    scale = 1.0 + noise_amplitude**2

    for step in range(steps):
        optimizer.zero_grad()
        q = F.softmax(pseudolabel_logits, dim=1)
        recon = model.decode(z, q)
        mse = F.mse_loss(recon, repeated_obs, reduction="mean")
        z_reg = 0.5 * (z**2).mean()
        prior_loss = -(repeated_prior * F.log_softmax(pseudolabel_logits, dim=1)).sum(dim=1).mean()
        loss = (
            mse
            + z_prior_lambda * scale * z_reg
            + prior_lambda * scale * prior_loss
        )
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            std = torch.sqrt(torch.tensor(infer_lr * (decay_base**step), device=device))
            pseudolabel_logits.add_(std * torch.randn_like(pseudolabel_logits))
            z.add_(std * torch.randn_like(z))

    with torch.no_grad():
        q = F.softmax(pseudolabel_logits, dim=1)
        posterior = q.view(batch_size, n_sample, num_classes).mean(dim=1)

    return posterior


def run_gbf_sequence(
    model: ConditionalVAE,
    volume_seq: np.ndarray,
    label_seq: np.ndarray,
    A: torch.Tensor,
    mean: float,
    std: float,
    device: torch.device,
    n_sample: int,
    steps: int,
    infer_lr: float,
    decay_base: float,
    z_prior_lambda: float,
    prior_lambda: float,
    noise_amplitude: float,
    log_path: Path | None,
    seq_name: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor], Counter[tuple[int, int]]]:
    num_classes = model.num_classes
    c = torch.full((1, num_classes), 1.0 / num_classes, device=device)
    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    misclass_counter: Counter[tuple[int, int]] = Counter()

    model.eval()
    for t in range(len(label_seq)):
        vol = volume_seq[t]
        obs = torch.from_numpy(((vol - mean) / std).astype(np.float32)).unsqueeze(0).to(device)
        truth = int(label_seq[t])

        if noise_amplitude > 0.0:
            obs = add_gaussian_noise(obs, noise_amplitude)

        c_prior = bayesian_predict(A, c)
        c = cvae_update(
            model=model,
            obs=obs,
            c_prior=c_prior,
            n_sample=n_sample,
            steps=steps,
            infer_lr=infer_lr,
            decay_base=decay_base,
            z_prior_lambda=z_prior_lambda,
            prior_lambda=prior_lambda,
            noise_amplitude=noise_amplitude,
        )

        pred = int(c.argmax(dim=1).item())
        prob_row = c.squeeze(0).cpu()
        label_tensor = torch.tensor([truth], dtype=torch.long)

        all_probs.append(prob_row.unsqueeze(0))
        all_labels.append(label_tensor)

        if truth != pred:
            misclass_counter[(truth, pred)] += 1

        if (t + 1) % 20 == 0 or (t + 1) == len(label_seq):
            correct = sum(
                p.argmax(dim=1).eq(l).sum().item()
                for p, l in zip(all_probs, all_labels)
            )
            total = sum(l.size(0) for l in all_labels)
            log_message(
                f"  {seq_name} frame {t + 1}/{len(label_seq)}  running accuracy: {correct / total:.4f}",
                log_path,
            )

    return all_probs, all_labels, misclass_counter


def evaluate_gbf(
    model: ConditionalVAE,
    volume_seqs: list[np.ndarray],
    label_seqs: list[np.ndarray],
    sample_ids: list[str],
    A: torch.Tensor,
    mean: float,
    std: float,
    device: torch.device,
    n_sample: int,
    steps: int,
    infer_lr: float,
    decay_base: float,
    z_prior_lambda: float,
    prior_lambda: float,
    noise_amplitude: float,
    log_path: Path | None,
) -> dict[str, float]:
    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    misclass_counter: Counter[tuple[int, int]] = Counter()

    for seq_idx, (volumes, labels, sid) in enumerate(
        zip(volume_seqs, label_seqs, sample_ids), start=1
    ):
        log_message(
            f"Sequence {seq_idx}/{len(volume_seqs)} sample_id={sid} length={len(labels)}",
            log_path,
        )
        seq_probs, seq_labels, seq_misc = run_gbf_sequence(
            model=model,
            volume_seq=volumes,
            label_seq=labels,
            A=A,
            mean=mean,
            std=std,
            device=device,
            n_sample=n_sample,
            steps=steps,
            infer_lr=infer_lr,
            decay_base=decay_base,
            z_prior_lambda=z_prior_lambda,
            prior_lambda=prior_lambda,
            noise_amplitude=noise_amplitude,
            log_path=log_path,
            seq_name=f"sample_id={sid}",
        )
        all_probs.extend(seq_probs)
        all_labels.extend(seq_labels)
        misclass_counter.update(seq_misc)

    probs_tensor = torch.cat(all_probs, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)
    return compute_and_print_metrics(probs_tensor, labels_tensor, misclass_counter)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_path or (args.output_dir / "gbf_classifier_progress.txt")

    if not args.model_path.is_file():
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"model_path: {args.model_path}\n")
        f.write(f"dataset_dir: {args.dataset_dir}\n")
        f.write(f"train_sample_ids: {args.train_min_sample_id}-{args.train_max_sample_id}\n")
        f.write(f"test_sample_ids: {args.sample_ids}\n")
        f.write(f"n_sample={args.n_sample} steps={args.steps} infer_lr={args.infer_lr}\n")
        f.write(f"decay_base={args.decay_base} z_prior_lambda={args.z_prior_lambda}\n")
        f.write(f"prior_lambda={args.prior_lambda} noise_amplitude={args.noise_amplitude}\n\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.model_path, device)
    mean = float(checkpoint["mean"])
    std = float(checkpoint["std"])
    num_classes = int(checkpoint["num_classes"])

    x, y, infos = load_dataset_arrays(args.dataset_dir)
    train_id_set = set(range(args.train_min_sample_id, args.train_max_sample_id + 1))
    test_ids = parse_sample_ids(args.sample_ids)

    log_message(f"Device: {device}", log_path)
    log_message(f"Model:  {args.model_path}", log_path)

    train_volumes, train_labels, train_sids = group_sequences_by_sample_id(
        x, y, infos, sample_id_set=train_id_set,
    )
    test_volumes, test_labels, test_sids = group_sequences_by_sample_id(
        x, y, infos, sample_id_set=test_ids,
    )

    log_message(f"\nEstimating transition matrix A from {len(train_labels)} training sequences...", log_path)
    A_np = estimate_transition_matrix_from_sequences(train_labels, num_classes)
    log_message(f"Transition matrix A:\n{np.round(A_np, 4)}", log_path)
    A = torch.from_numpy(A_np).float().to(device)

    total_frames = sum(len(seq) for seq in test_labels)
    log_message(
        f"\nTest sequences: n={len(test_volumes)}  total_frames={total_frames}  "
        f"sample_ids={','.join(test_sids)}",
        log_path,
    )
    if args.noise_amplitude > 0.0:
        log_message(f"Gaussian noise amplitude: {args.noise_amplitude}", log_path)

    log_message("\n--- GBF filtering ---", log_path)
    metrics = evaluate_gbf(
        model=model,
        volume_seqs=test_volumes,
        label_seqs=test_labels,
        sample_ids=test_sids,
        A=A,
        mean=mean,
        std=std,
        device=device,
        n_sample=args.n_sample,
        steps=args.steps,
        infer_lr=args.infer_lr,
        decay_base=args.decay_base,
        z_prior_lambda=args.z_prior_lambda,
        prior_lambda=args.prior_lambda,
        noise_amplitude=args.noise_amplitude,
        log_path=log_path,
    )

    result = {
        "model_path": str(args.model_path),
        "train_sample_id_range": [args.train_min_sample_id, args.train_max_sample_id],
        "test_sample_ids": args.sample_ids,
        "test_sequence_lengths": [len(seq) for seq in test_labels],
        "n_sample": args.n_sample,
        "steps": args.steps,
        "infer_lr": args.infer_lr,
        "decay_base": args.decay_base,
        "z_prior_lambda": args.z_prior_lambda,
        "prior_lambda": args.prior_lambda,
        "noise_amplitude": args.noise_amplitude,
        "transition": A_np.tolist(),
        **metrics,
    }

    metrics_path = args.output_dir / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    log_message("Test metrics:", log_path)
    for key in ("accuracy", "coverage_75", "brier", "ece"):
        log_message(f"  {key}: {metrics[key]:.4f}", log_path)
    log_message(f"Metrics saved to {metrics_path}", log_path)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "gbf_classification_result.txt"
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write(
            f"model={args.model_path.name} noise_amplitude={args.noise_amplitude:.4f} "
            f"prior_lambda={args.prior_lambda} "
            f"accuracy={metrics['accuracy']:.4f} coverage_75={metrics['coverage_75']:.4f} "
            f"brier={metrics['brier']:.4f} ece={metrics['ece']:.4f} "
            f"n_sample={args.n_sample} steps={args.steps} "
            f"infer_lr={args.infer_lr} decay_base={args.decay_base} "
            f"z_prior_lambda={args.z_prior_lambda} "
            f"sample_ids={args.sample_ids}\n"
        )
    log_message(f"Summary appended to {summary_path}", log_path)


if __name__ == "__main__":
    main()
