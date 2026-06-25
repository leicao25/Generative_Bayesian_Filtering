"""
DeepBayes GBZ Bayes classifier on LPBF test set.

For each class c, estimate ELBO with K importance samples from q(z|x, y_c).
Predict: y* = argmax_c ELBO_c(x)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cvae_train import LPBFDataset, set_seed
from deepbayes_train import GBZ
from utils import DEFAULT_TEST_SAMPLE_IDS, add_gaussian_noise, compute_and_print_metrics, parse_sample_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepBayes GBZ classifier on LPBF test set (deepbayes_classifier).")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--model-path", type=Path, default=Path("outputs/deepbayes_train/final_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/deepbayes_classifier"))
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--K", type=int, default=25, help="Importance samples per class")
    parser.add_argument(
        "--noise-amplitude",
        type=float,
        default=0.07,
        help="Gaussian noise std added to inputs before inference",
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


def load_model(model_path: Path, device: torch.device) -> tuple[GBZ, dict]:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = GBZ(
        input_channels=checkpoint["input_channels"],
        num_classes=checkpoint["num_classes"],
        latent_dim=checkpoint["latent_dim"],
        input_size=tuple(checkpoint["input_size"]),
        dim_h=checkpoint["dim_h"],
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


def elbo_per_class(model: GBZ, x: torch.Tensor, c_idx: int, k: int, device: torch.device) -> torch.Tensor:
    batch_size = x.size(0)
    c = torch.zeros(batch_size, model.num_classes, device=device)
    c[:, c_idx] = 1.0

    x_rep = x.repeat_interleave(k, dim=0)
    c_rep = c.repeat_interleave(k, dim=0)

    with torch.no_grad():
        mu, logvar = model.encode(x_rep, c_rep)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)

        recon_x = model.decode(z)
        logp_x = -F.mse_loss(
            recon_x.view(batch_size * k, -1),
            x_rep.view(batch_size * k, -1),
            reduction="none",
        ).sum(dim=1)

        logit_y = model.pyz(z)
        logp_y = F.log_softmax(logit_y, dim=1)[:, c_idx]

        log_pz = -0.5 * z.pow(2).sum(dim=1)
        log_qz = -0.5 * (((z - mu) / std).pow(2) + logvar).sum(dim=1)

        elbo_k = logp_x + logp_y + log_pz - log_qz
        elbo_k = elbo_k.view(batch_size, k)
        elbo = torch.logsumexp(elbo_k, dim=1) - torch.log(torch.tensor(k, dtype=torch.float32, device=device))

    return elbo


def evaluate_classifier(
    model: GBZ,
    loader: DataLoader,
    device: torch.device,
    k: int,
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

        elbos = torch.stack(
            [elbo_per_class(model, data, c, k, device) for c in range(model.num_classes)],
            dim=1,
        )
        probs = F.softmax(elbos, dim=1)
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
            condition_vector = [round(float(v), 4) for v in probs[i].cpu().tolist()]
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
            log_message(f"  [{total_so_far}] running accuracy: {correct_so_far / total_so_far:.4f}", log_path)

    all_probs_tensor = torch.cat(all_probs, dim=0)
    all_labels_tensor = torch.cat(all_labels, dim=0)
    return compute_and_print_metrics(all_probs_tensor, all_labels_tensor, misclass_counter)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_path or (args.output_dir / "deepbayes_classifier_progress.txt")

    if not args.model_path.is_file():
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"model_path: {args.model_path}\n")
        f.write(f"dataset_dir: {args.dataset_dir}\n")
        f.write(f"sample_ids: {args.sample_ids}\n")
        f.write(f"K={args.K} noise_amplitude={args.noise_amplitude}\n\n")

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
        k=args.K,
        noise_amplitude=args.noise_amplitude,
        log_path=log_path,
    )

    result = {
        "test_summary": test_summary,
        "K": args.K,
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
    summary_path = results_dir / "deepbayes_classification_result.txt"
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write(
            f"model={args.model_path.name} K={args.K} "
            f"noise_amplitude={args.noise_amplitude:.4f} "
            f"accuracy={metrics['accuracy']:.4f} coverage_75={metrics['coverage_75']:.4f} "
            f"brier={metrics['brier']:.4f} ece={metrics['ece']:.4f} "
            f"sample_ids={args.sample_ids}\n"
        )
    log_message(f"Summary appended to {summary_path}", log_path)


if __name__ == "__main__":
    main()
