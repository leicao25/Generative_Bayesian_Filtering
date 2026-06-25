"""
Train a conditional VAE on LPBF data with standard ELBO (beta=1.0):
    loss = MSE(recon, x) + KL(q(z|x,c) || p(z))

Uses a compact ScaleConditionalVAE (~half the channels of the first shallow variant; 3 encoder / 2 decoder blocks).
All samples in train_sample_id range (default 1–65) used for training; saves the last epoch checkpoint.

Outputs:
  outputs/scale_train/final_model.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cvae_train import (
    LPBFDataset,
    filter_by_sample_id_range,
    load_infos,
    run_epoch,
    set_seed,
    summarize_split,
)

MODEL_ARCH = "scale_conditional_vae"
BOTTLENECK_CHANNELS = 32
BOTTLENECK_SPATIAL = (4, 4, 4)
ENCODER_CHANNELS = (16, 32, BOTTLENECK_CHANNELS)
DECODER_CHANNELS = (BOTTLENECK_CHANNELS, 32, 16)
DROPOUT3D = 0.2
DROPOUT = 0.3


class ScaleConditionalVAE(nn.Module):
    """Shallower conditional VAE for scale_train / scale_classifier."""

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
        self.bottleneck_channels = BOTTLENECK_CHANNELS

        enc_in, enc_mid, enc_out = ENCODER_CHANNELS
        self.encoder = nn.Sequential(
            nn.Conv3d(1 + num_classes, enc_in, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout3d(DROPOUT3D),
            nn.Conv3d(enc_in, enc_mid, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout3d(DROPOUT3D),
            nn.Conv3d(enc_mid, enc_out, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout3d(DROPOUT3D),
            nn.AdaptiveAvgPool3d(BOTTLENECK_SPATIAL),
        )

        hidden_dim = BOTTLENECK_CHANNELS * BOTTLENECK_SPATIAL[0] * BOTTLENECK_SPATIAL[1] * BOTTLENECK_SPATIAL[2]
        self.fc_dropout = nn.Dropout(DROPOUT)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder_input = nn.Linear(latent_dim + num_classes, hidden_dim)
        dec_in, dec_mid, dec_out = DECODER_CHANNELS
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(dec_in, dec_mid, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout3d(DROPOUT3D),
            nn.ConvTranspose3d(dec_mid, dec_out, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout3d(DROPOUT3D),
            nn.Conv3d(dec_out, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout3d(DROPOUT3D),
            nn.Conv3d(8, 1, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, depth, height, width = x.shape
        x = x.unsqueeze(1)
        label_map = labels[:, :, None, None, None].expand(batch_size, self.num_classes, depth, height, width)
        h = torch.cat([x, label_map], dim=1)
        h = self.encoder(h)
        h = self.fc_dropout(h.flatten(start_dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z, labels], dim=1)
        h = self.fc_dropout(self.decoder_input(h))
        h = h.view(-1, self.bottleneck_channels, *BOTTLENECK_SPATIAL)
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


def build_scale_model_from_checkpoint(checkpoint: dict, device: torch.device) -> ScaleConditionalVAE:
    arch = checkpoint.get("model_arch", MODEL_ARCH)
    if arch != MODEL_ARCH:
        raise ValueError(
            f"Unsupported model_arch={arch!r}; expected {MODEL_ARCH!r}. "
            "Retrain with scale_train.py or use a matching checkpoint."
        )
    model = ScaleConditionalVAE(
        input_channels=checkpoint["input_channels"],
        num_classes=checkpoint["num_classes"],
        latent_dim=checkpoint["latent_dim"],
        input_size=tuple(checkpoint["input_size"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train standard ELBO CVAE on LPBF data (scale_train).")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/scale_train"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-min-sample-id", type=int, default=1)
    parser.add_argument("--train-max-sample-id", type=int, default=65)
    return parser.parse_args()


def build_train_split(
    dataset_dir: Path,
    train_min_sample_id: int,
    train_max_sample_id: int,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, object]]:
    x_path = dataset_dir / "X.npy"
    y_path = dataset_dir / "y.npy"
    infos_path = dataset_dir / "infos.json"
    missing_paths = [path for path in [x_path, y_path, infos_path] if not path.exists()]
    if missing_paths:
        missing_text = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Missing dataset files: {missing_text}")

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

    splits = {
        "train": (train_x, train_y),
    }
    split_summary = {
        "train": summarize_split(train_y, train_infos),
    }
    return splits, split_summary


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

    train_x, train_y = splits["train"]
    loaders = {
        "train": DataLoader(
            LPBFDataset(train_x, train_y, mean=mean, std=std),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }
    return loaders, mean, std


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits, split_summary = build_train_split(
        dataset_dir=args.dataset_dir,
        train_min_sample_id=args.train_min_sample_id,
        train_max_sample_id=args.train_max_sample_id,
    )

    train_y = splits["train"][1]
    print(
        f"train: total={len(train_y)}, "
        f"label0={int(np.sum(train_y == 0))}, label1={int(np.sum(train_y == 1))}"
    )

    loaders, mean, std = create_dataloaders(
        splits=splits,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    sample_shape = splits["train"][0].shape[1:]
    input_channels = sample_shape[0]
    input_size = (sample_shape[1], sample_shape[2])
    num_classes = int(np.max(splits["train"][1])) + 1
    beta = 1.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScaleConditionalVAE(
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

    log_path = args.output_dir / "scale_train.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("Scale CVAE training log (ScaleConditionalVAE, standard ELBO, beta=1.0)\n\n")
        f.write(f"train_sample_id_range: [{args.train_min_sample_id}, {args.train_max_sample_id}]\n")
        f.write(json.dumps(split_summary, ensure_ascii=False, indent=2))
        f.write("\n\n")

    history: list[dict[str, float]] = []
    last_train_metrics: dict[str, float] | None = None

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], device, beta, optimizer=optimizer)
        last_train_metrics = train_metrics

        epoch_record = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.6f} | "
            f"train_recon={train_metrics['recon_loss']:.6f} | "
            f"train_kl={train_metrics['kl_loss']:.6f}"
        )
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"Epoch {epoch:03d} | train_loss={train_metrics['loss']:.6f} | "
                f"train_recon={train_metrics['recon_loss']:.6f} | "
                f"train_kl={train_metrics['kl_loss']:.6f}\n"
            )

    if not history or last_train_metrics is None:
        raise RuntimeError("Training did not produce a valid model state.")

    final_train_metrics = run_epoch(model, loaders["train"], device, beta, optimizer=None)

    checkpoint = {
        "model_arch": MODEL_ARCH,
        "model_state_dict": model.state_dict(),
        "mean": mean,
        "std": std,
        "input_channels": input_channels,
        "input_size": input_size,
        "num_classes": num_classes,
        "latent_dim": args.latent_dim,
        "bottleneck_channels": BOTTLENECK_CHANNELS,
        "encoder_channels": list(ENCODER_CHANNELS),
        "decoder_channels": list(DECODER_CHANNELS),
        "dropout3d": DROPOUT3D,
        "dropout": DROPOUT,
        "beta": beta,
        "selection_metric": "last_epoch",
        "last_epoch": args.epochs,
        "last_train_loss": last_train_metrics["loss"],
        "split_summary": split_summary,
        "args": vars(args),
        "final_metrics": {
            "train": final_train_metrics,
        },
    }
    torch.save(checkpoint, args.output_dir / "final_model.pt")

    with open(args.output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    with open(args.output_dir / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "split_summary": split_summary,
                "train": final_train_metrics,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"\nSaved last epoch (epoch {args.epochs}) | "
        f"train_loss={last_train_metrics['loss']:.6f}"
    )
    print(f"Saved model to {args.output_dir / 'final_model.pt'}")


if __name__ == "__main__":
    main()
