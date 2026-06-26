"""Train conditional VAE on LPBF volumes."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from utils import DEFAULT_TEST_SAMPLE_IDS, parse_sample_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a conditional VAE on LPBF data (cvae_train).")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cvae_train"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--train-min-sample-id", type=int, default=1)
    parser.add_argument("--train-max-sample-id", type=int, default=65)
    parser.add_argument(
        "--test-sample-ids",
        type=str,
        default=DEFAULT_TEST_SAMPLE_IDS,
        help=f"Comma-separated test sample_id list (default: {DEFAULT_TEST_SAMPLE_IDS})",
    )
    return parser.parse_args()


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def one_hot(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(labels, num_classes=num_classes).float()


class LPBFDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, mean: float, std: float) -> None:
        x = x.astype(np.float32)
        x = (x - mean) / std
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class ConditionalVAE(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        latent_dim: int,
        input_size: tuple[int, int],
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.input_size = input_size
        self.sequence_length = input_channels
        self.spatial_size = input_size

        self.encoder = nn.Sequential(
            nn.Conv3d(1 + num_classes, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 192, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(192),
            nn.ReLU(inplace=True),
            nn.Conv3d(192, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((4, 4, 4)),
        )

        hidden_dim = 256 * 4 * 4 * 4
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder_input = nn.Linear(latent_dim + num_classes, hidden_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(256, 192, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(192),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(192, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 1, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, depth, height, width = x.shape
        x = x.unsqueeze(1)
        label_map = labels[:, :, None, None, None].expand(batch_size, self.num_classes, depth, height, width)
        h = torch.cat([x, label_map], dim=1)
        h = self.encoder(h)
        h = h.flatten(start_dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z, labels], dim=1)
        h = self.decoder_input(h)
        h = h.view(-1, 256, 4, 4, 4)
        recon = self.decoder(h)
        depth = self.sequence_length
        height, width = self.spatial_size
        recon = F.interpolate(recon, size=(depth, height, width), mode="trilinear", align_corners=False)
        return recon.squeeze(1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, labels)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, labels)
        return recon, mu, logvar


def load_infos(info_path: Path) -> list[dict[str, object]]:
    with open(info_path, "r", encoding="utf-8") as f:
        return json.load(f)


def filter_by_sample_id_range(
    x: np.ndarray,
    y: np.ndarray,
    infos: list[dict[str, object]],
    min_sample_id: int,
    max_sample_id: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    if len(x) != len(y) or len(x) != len(infos):
        raise ValueError("Dataset arrays and info metadata do not have the same length.")

    selected_indices = []
    for idx, info in enumerate(infos):
        sample_id = int(str(info["sample_id"]))
        if min_sample_id <= sample_id <= max_sample_id:
            selected_indices.append(idx)

    if not selected_indices:
        raise ValueError(
            f"No samples found for sample_id range [{min_sample_id}, {max_sample_id}] in the provided split."
        )

    filtered_infos = [infos[idx] for idx in selected_indices]
    return x[selected_indices], y[selected_indices], filtered_infos


def filter_by_sample_ids(
    x: np.ndarray,
    y: np.ndarray,
    infos: list[dict[str, object]],
    sample_id_set: set[int],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    if len(x) != len(y) or len(x) != len(infos):
        raise ValueError("Dataset arrays and info metadata do not have the same length.")
    selected_indices = [
        idx for idx, info in enumerate(infos)
        if int(str(info["sample_id"])) in sample_id_set
    ]
    if not selected_indices:
        raise ValueError(f"No samples found for sample_ids={sorted(sample_id_set)}.")
    filtered_infos = [infos[idx] for idx in selected_indices]
    return x[selected_indices], y[selected_indices], filtered_infos


def build_splits(
    dataset_dir: Path,
    train_min_sample_id: int,
    train_max_sample_id: int,
    test_sample_ids: set[int],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, list[dict[str, object]]]]:
    x_path = dataset_dir / "X.npy"
    y_path = dataset_dir / "y.npy"
    infos_path = dataset_dir / "infos.json"

    required_paths = [x_path, y_path, infos_path]
    missing_paths = [path for path in required_paths if not path.exists()]
    if missing_paths:
        missing_text = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            f"Missing dataset files: {missing_text}. Run dataset_generation.py first to create train/test splits."
        )

    x = np.load(x_path)
    y = np.load(y_path).astype(np.int64)
    infos = load_infos(infos_path)

    train_x, train_y, train_infos = filter_by_sample_id_range(
        x,
        y,
        infos,
        min_sample_id=train_min_sample_id,
        max_sample_id=train_max_sample_id,
    )
    test_x, test_y, test_infos = filter_by_sample_ids(
        x,
        y,
        infos,
        sample_id_set=test_sample_ids,
    )

    splits = {
        "train": (train_x, train_y),
        "test": (test_x, test_y),
    }
    split_infos = {
        "train": train_infos,
        "test": test_infos,
    }
    return splits, split_infos


def create_dataloaders(
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    num_workers: int,
) -> tuple[dict[str, DataLoader], float, float]:
    train_x, _ = splits["train"]
    mean = float(train_x.mean())
    std = float(train_x.std())
    if std == 0:
        std = 1.0

    datasets = {
        name: LPBFDataset(split_x, split_y, mean=mean, std=std)
        for name, (split_x, split_y) in splits.items()
    }

    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
    }
    return loaders, mean, std


def vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    recon_loss = F.mse_loss(recon_x, x, reduction="mean")
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_recon = 0.0
    total_kl = 0.0
    total_count = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        labels = one_hot(targets, model.num_classes)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            recon, mu, logvar = model(inputs, labels)
            loss, recon_loss, kl_loss = vae_loss(recon, inputs, mu, logvar, beta)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_recon += recon_loss.item() * batch_size
        total_kl += kl_loss.item() * batch_size
        total_count += batch_size

    if total_count == 0:
        return {"loss": 0.0, "recon_loss": 0.0, "kl_loss": 0.0}

    return {
        "loss": total_loss / total_count,
        "recon_loss": total_recon / total_count,
        "kl_loss": total_kl / total_count,
    }


def save_reconstruction_preview(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_path: Path,
) -> None:
    model.eval()
    with torch.no_grad():
        inputs, targets = next(iter(loader))
        inputs = inputs[:4].to(device)
        labels = one_hot(targets[:4].to(device), model.num_classes)
        recon, _, _ = model(inputs, labels)

    preview = {
        "input": inputs.cpu().numpy(),
        "reconstruction": recon.cpu().numpy(),
        "labels": targets[:4].cpu().numpy(),
    }
    np.save(output_path, preview, allow_pickle=True)


def summarize_split(split_y: np.ndarray, split_infos: list[dict[str, object]]) -> dict[str, object]:
    sample_ids = sorted({str(info["sample_id"]) for info in split_infos})
    return {
        "total": int(len(split_y)),
        "label0": int(np.sum(split_y == 0)),
        "label1": int(np.sum(split_y == 1)),
        "sample_ids": sample_ids,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits, split_infos = build_splits(
        dataset_dir=args.dataset_dir,
        train_min_sample_id=args.train_min_sample_id,
        train_max_sample_id=args.train_max_sample_id,
        test_sample_ids=parse_sample_ids(args.test_sample_ids),
    )

    split_summary = {}
    for split_name, (_, split_y) in splits.items():
        summary = summarize_split(split_y, split_infos[split_name])
        split_summary[split_name] = summary
    print("Dataset summary:")
    total_samples = sum(int(summary["total"]) for summary in split_summary.values())
    total_label0 = sum(int(summary["label0"]) for summary in split_summary.values())
    total_label1 = sum(int(summary["label1"]) for summary in split_summary.values())
    print(f"all: total={total_samples}, label0={total_label0}, label1={total_label1}")
    for split_name, summary in split_summary.items():
        print(
            f"{split_name}: total={summary['total']}, "
            f"label0={summary['label0']}, label1={summary['label1']}, "
            f"sample_ids={summary['sample_ids'][0]}-{summary['sample_ids'][-1]}"
        )
    print("")

    loaders, mean, std = create_dataloaders(
        splits=splits,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    sample_shape = splits["train"][0].shape[1:]
    input_channels = sample_shape[0]
    input_size = (sample_shape[1], sample_shape[2])
    num_classes = int(max(np.max(splits["train"][1]), np.max(splits["test"][1]))) + 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalVAE(
        input_channels=input_channels,
        num_classes=num_classes,
        latent_dim=args.latent_dim,
        input_size=input_size,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history: list[dict[str, float]] = []
    log_path = args.output_dir / "cvae_train.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("Conditional VAE training log (cvae_train)\n\n")
        f.write(f"train_sample_id_range: [{args.train_min_sample_id}, {args.train_max_sample_id}]\n")
        f.write(f"test_sample_ids: {args.test_sample_ids}\n")
        f.write(json.dumps(split_summary, ensure_ascii=False, indent=2))
        f.write("\n\n")

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], device, args.beta, optimizer=optimizer)

        epoch_metrics = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
        }
        history.append(epoch_metrics)

        print(f"Epoch {epoch:03d} | train_loss={train_metrics['loss']:.6f}")

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"Epoch {epoch:03d} | train_loss={train_metrics['loss']:.6f}\n")

        if epoch % 20 == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "mean": mean,
                    "std": std,
                    "input_channels": input_channels,
                    "input_size": input_size,
                    "num_classes": num_classes,
                    "latent_dim": args.latent_dim,
                    "args": vars(args),
                    "split_summary": split_summary,
                    "train_metrics": train_metrics,
                },
                args.output_dir / "checkpoint.pt",
            )

    final_train_metrics = run_epoch(model, loaders["train"], device, args.beta, optimizer=None)
    final_test_metrics = run_epoch(model, loaders["test"], device, args.beta, optimizer=None)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "mean": mean,
            "std": std,
            "input_channels": input_channels,
            "input_size": input_size,
            "num_classes": num_classes,
            "latent_dim": args.latent_dim,
            "args": vars(args),
            "split_summary": split_summary,
            "final_metrics": {
                "train": final_train_metrics,
                "test": final_test_metrics,
            },
        },
        args.output_dir / "final_model.pt",
    )

    with open(args.output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    with open(args.output_dir / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "split_summary": split_summary,
                "train": final_train_metrics,
                "test": final_test_metrics,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    save_reconstruction_preview(model, loaders["test"], device, args.output_dir / "reconstruction_preview.npy")

    print("\nFinal metrics:")
    print(
        json.dumps(
            {
                "split_summary": split_summary,
                "train": final_train_metrics,
                "test": final_test_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
