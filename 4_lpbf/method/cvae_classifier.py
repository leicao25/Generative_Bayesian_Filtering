"""CVAE Bayes classifier."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cvae_train import ConditionalVAE, LPBFDataset, set_seed
from utils import DEFAULT_TEST_SAMPLE_IDS, add_gaussian_noise, compute_and_print_metrics, parse_sample_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify LPBF samples with a trained CVAE (cvae_classifier).")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--model-path", type=Path, default=Path("outputs/cvae_train/final_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cvae_classifier"))
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-sample", type=int, default=5)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--infer-lr", type=float, default=0.001)
    parser.add_argument(
        "--decay-base",
        type=float,
        default=0.85,
        help="Per-step multiplier on SGLD perturbation scale: infer_lr * decay_base**step",
    )
    parser.add_argument("--z-prior-lambda", type=float, default=0.5)
    parser.add_argument(
        "--noise-amplitude",
        type=float,
        default=0.07,
        help="Gaussian noise std added to inputs; z-prior weight scales as (1 + amplitude^2)",
    )
    parser.add_argument(
        "--sample-ids",
        type=str,
        default=DEFAULT_TEST_SAMPLE_IDS,
        help=f"Comma-separated sample_id list for test set (default: {DEFAULT_TEST_SAMPLE_IDS})",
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


def create_test_loader(
    dataset_dir: Path,
    mean: float,
    std: float,
    batch_size: int,
    num_workers: int,
    sample_ids: set[int],
) -> tuple[DataLoader, dict[str, object]]:
    x_path = dataset_dir / "X.npy"
    y_path = dataset_dir / "y.npy"
    infos_path = dataset_dir / "infos.json"
    missing_paths = [path for path in [x_path, y_path, infos_path] if not path.exists()]
    if missing_paths:
        missing_text = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Missing dataset files: {missing_text}")

    x = np.load(x_path)
    y = np.load(y_path).astype(np.int64)
    with open(infos_path, "r", encoding="utf-8") as f:
        infos = json.load(f)

    if len(x) != len(y) or len(x) != len(infos):
        raise ValueError("Dataset arrays and info metadata do not have the same length.")

    selected_indices = []
    found_ids: set[int] = set()
    for idx, info in enumerate(infos):
        sample_id = int(str(info["sample_id"]))
        if sample_id in sample_ids:
            selected_indices.append(idx)
            found_ids.add(sample_id)

    missing_ids = sorted(sample_ids - found_ids)
    if missing_ids:
        raise ValueError(f"Sample ids not found in dataset: {missing_ids}")

    if not selected_indices:
        raise ValueError(f"No samples found for sample_ids={sorted(sample_ids)}.")

    x_test = x[selected_indices]
    y_test = y[selected_indices]
    test_infos = [infos[idx] for idx in selected_indices]
    dataset = LPBFDataset(x_test, y_test, mean=mean, std=std)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    summary = {
        "total": int(len(y_test)),
        "label0": int(np.sum(y_test == 0)),
        "label1": int(np.sum(y_test == 1)),
        "sample_ids": sorted({str(info["sample_id"]) for info in test_infos}),
    }
    return loader, summary


def classify_batch(
    model: ConditionalVAE,
    data: torch.Tensor,
    n_sample: int,
    steps: int,
    infer_lr: float,
    decay_base: float,
    z_prior_lambda: float,
    noise_amplitude: float,
) -> torch.Tensor:
    batch_size = data.size(0)
    repeated_data = data.repeat_interleave(n_sample, dim=0)

    pseudolabel_logits = torch.zeros(
        batch_size * n_sample,
        model.num_classes,
        device=data.device,
        requires_grad=True,
    )

    with torch.no_grad():
        init_c = F.softmax(pseudolabel_logits, dim=1)
        mu_z, logvar_z = model.encode(repeated_data, init_c)
        z_init = mu_z + torch.exp(0.5 * logvar_z) * torch.randn_like(mu_z)
    z = z_init.detach().requires_grad_(True)

    optimizer = optim.AdamW([pseudolabel_logits, z], lr=infer_lr)

    for step in range(steps):
        optimizer.zero_grad()
        normalized_pseudolabels = F.softmax(pseudolabel_logits, dim=1)
        recon = model.decode(z, normalized_pseudolabels)
        mse = F.mse_loss(recon, repeated_data, reduction="mean")
        z_reg = 0.5 * (z**2).mean()
        loss = mse + z_prior_lambda * z_reg * (1 + noise_amplitude**2)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            std = torch.sqrt(torch.tensor(infer_lr * (decay_base**step), device=data.device))
            pseudolabel_logits.add_(std * torch.randn_like(pseudolabel_logits))
            z.add_(std * torch.randn_like(z))

    with torch.no_grad():
        normalized_pseudolabels = F.softmax(pseudolabel_logits, dim=1)
        probs = normalized_pseudolabels.view(batch_size, n_sample, model.num_classes).mean(dim=1)

    return probs


def evaluate_classifier(
    model: ConditionalVAE,
    loader: DataLoader,
    device: torch.device,
    n_sample: int,
    steps: int,
    infer_lr: float,
    decay_base: float,
    z_prior_lambda: float,
    noise_amplitude: float,
    log_path: Path | None = None,
) -> dict[str, float]:
    model.eval()
    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    misclass_counter: Counter[tuple[int, int]] = Counter()
    total_batches = len(loader)
    sample_offset = 0

    for batch_idx, (data, labels) in enumerate(loader, start=1):
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if noise_amplitude > 0.0:
            data = add_gaussian_noise(data, noise_amplitude)

        probs = classify_batch(
            model=model,
            data=data,
            n_sample=n_sample,
            steps=steps,
            infer_lr=infer_lr,
            decay_base=decay_base,
            z_prior_lambda=z_prior_lambda,
            noise_amplitude=noise_amplitude,
        )
        preds = probs.argmax(dim=1)
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

        for true, pred in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            if true != pred:
                misclass_counter[(int(true), int(pred))] += 1

        log_message(f"batch {batch_idx:03d}/{total_batches:03d}", log_path)
        for i in range(data.size(0)):
            global_idx = sample_offset + i
            true_label = int(labels[i].item())
            pred_label = int(preds[i].item())
            condition_vector = [round(float(v), 4) for v in probs[i].detach().cpu().tolist()]
            log_message(
                f"sample {global_idx:03d} | "
                f"true={true_label} | pred={pred_label} | "
                f"condition_vector={condition_vector}",
                log_path,
            )
        sample_offset += data.size(0)

        if batch_idx % 5 == 0:
            correct_so_far = sum(p.argmax(dim=1).eq(l).sum().item() for p, l in zip(all_probs, all_labels))
            total_so_far = sum(label_tensor.size(0) for label_tensor in all_labels)
            running_acc = correct_so_far / total_so_far
            log_message(f"  [{total_so_far}] running accuracy: {running_acc:.4f}", log_path)

    all_probs_tensor = torch.cat(all_probs, dim=0)
    all_labels_tensor = torch.cat(all_labels, dim=0)
    return compute_and_print_metrics(all_probs_tensor, all_labels_tensor, misclass_counter)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_path or (args.output_dir / "cvae_classifier_progress.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"model_path: {args.model_path}\n")
        f.write(f"dataset_dir: {args.dataset_dir}\n")
        f.write(f"sample_ids: {args.sample_ids}\n")
        f.write(f"n_sample={args.n_sample} steps={args.steps} infer_lr={args.infer_lr}\n")
        f.write(f"decay_base={args.decay_base} z_prior_lambda={args.z_prior_lambda}\n")
        f.write(f"noise_amplitude={args.noise_amplitude}\n\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.model_path, device)
    test_loader, test_summary = create_test_loader(
        dataset_dir=args.dataset_dir,
        mean=float(checkpoint["mean"]),
        std=float(checkpoint["std"]),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sample_ids=parse_sample_ids(args.sample_ids),
    )

    log_message(
        "test split: "
        f"total={test_summary['total']} | "
        f"label0={test_summary['label0']} | "
        f"label1={test_summary['label1']} | "
        f"sample_ids={','.join(test_summary['sample_ids'])}",
        log_path,
    )
    if args.noise_amplitude > 0.0:
        log_message(f"Gaussian noise amplitude: {args.noise_amplitude}", log_path)

    metrics = evaluate_classifier(
        model=model,
        loader=test_loader,
        device=device,
        n_sample=args.n_sample,
        steps=args.steps,
        infer_lr=args.infer_lr,
        decay_base=args.decay_base,
        z_prior_lambda=args.z_prior_lambda,
        noise_amplitude=args.noise_amplitude,
        log_path=log_path,
    )

    result = {
        "test_summary": test_summary,
        "n_sample": args.n_sample,
        "steps": args.steps,
        "infer_lr": args.infer_lr,
        "decay_base": args.decay_base,
        "z_prior_lambda": args.z_prior_lambda,
        "noise_amplitude": args.noise_amplitude,
        "sample_ids": args.sample_ids,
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
    summary_path = results_dir / "cvae_classification_result.txt"
    model_name = args.model_path.name
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write(
            f"model={model_name} noise_amplitude={args.noise_amplitude:.4f} "
            f"accuracy={metrics['accuracy']:.4f} coverage_75={metrics['coverage_75']:.4f} "
            f"brier={metrics['brier']:.4f} ece={metrics['ece']:.4f} "
            f"n_sample={args.n_sample} steps={args.steps} "
            f"infer_lr={args.infer_lr} decay_base={args.decay_base} "
            f"z_prior_lambda={args.z_prior_lambda}\n"
        )
    log_message(f"Summary appended to {summary_path}", log_path)


if __name__ == "__main__":
    main()
