"""
DeepBayes GBZ (model F) for LPBF 3D volumes.

  Encoder q(z|x,y): 3D CNN(x) → features, FC([features, y]) → (mu, logvar)
  Decoder p(x|z):   3D deconv (same backbone as cvae_train decoder, z only)
  Classifier p(y|z): MLP(z) → logits

Training objective (per batch sum, normalized by dataset size):
  L = MSE(recon, x) + CE(logit_y, y) + beta * KL

Outputs:
  outputs/deepbayes_train/final_model.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cvae_train import (
    LPBFDataset,
    filter_by_sample_id_range,
    load_infos,
    one_hot,
    set_seed,
    summarize_split,
)


class GBZ(nn.Module):
    """GBZ model F on LPBF 3D data (binary/multi-class)."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        latent_dim: int,
        input_size: tuple[int, int],
        dim_h: int = 256,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.input_size = input_size
        self.sequence_length = input_channels
        self.spatial_size = input_size
        self.dim_h = dim_h

        self.encoder = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ELU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ELU(inplace=True),
            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ELU(inplace=True),
            nn.Conv3d(128, 192, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(192),
            nn.ELU(inplace=True),
            nn.Conv3d(192, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(256),
            nn.ELU(inplace=True),
            nn.AdaptiveAvgPool3d((4, 4, 4)),
        )

        self.hidden_dim = 256 * 4 * 4 * 4
        self.enc_fc_fea = nn.Linear(self.hidden_dim, dim_h)
        self.enc_fc_mu = nn.Linear(dim_h + num_classes, latent_dim)
        self.enc_fc_logvar = nn.Linear(dim_h + num_classes, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, self.hidden_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(256, 192, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(192),
            nn.ELU(inplace=True),
            nn.ConvTranspose3d(192, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ELU(inplace=True),
            nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ELU(inplace=True),
            nn.ConvTranspose3d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ELU(inplace=True),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ELU(inplace=True),
            nn.Conv3d(16, 1, kernel_size=3, padding=1),
        )

        self.pyz_fc1 = nn.Linear(latent_dim, dim_h)
        self.pyz_fc2 = nn.Linear(dim_h, num_classes)

    def encode(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.unsqueeze(1)
        h = self.encoder(x).flatten(start_dim=1)
        fea = F.elu(self.enc_fc_fea(h))
        fea_c = torch.cat([fea, c], dim=1)
        return self.enc_fc_mu(fea_c), self.enc_fc_logvar(fea_c)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.dec_fc(z))
        h = h.view(-1, 256, 4, 4, 4)
        recon = self.decoder(h)
        depth = self.sequence_length
        height, width = self.spatial_size
        recon = F.interpolate(recon, size=(depth, height, width), mode="trilinear", align_corners=False)
        return recon.squeeze(1)

    def pyz(self, z: torch.Tensor) -> torch.Tensor:
        return self.pyz_fc2(F.elu(self.pyz_fc1(z)))

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(
        self, x: torch.Tensor, c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        logit_y = self.pyz(z)
        return recon_x, logit_y, mu, logvar


def loss_function(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    logit_y: torch.Tensor,
    y_idx: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    batch_size = x.size(0)
    mse = F.mse_loss(
        recon_x.view(batch_size, -1),
        x.view(batch_size, -1),
        reduction="sum",
    )
    ce = F.cross_entropy(logit_y, y_idx, reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + ce + beta * kld


def run_epoch(
    model: GBZ,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    optimizer: optim.Optimizer | None = None,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0

    for data, labels in loader:
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        c = one_hot(labels, model.num_classes)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            recon_x, logit_y, mu, logvar = model(data, c)
            loss = loss_function(recon_x, data, logit_y, labels, mu, logvar, beta)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += loss.detach().item()

    return total_loss / len(loader.dataset)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DeepBayes GBZ on LPBF data (deepbayes_train).")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/deepbayes_train"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--dim-h", type=int, default=256)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--train-min-sample-id", type=int, default=1)
    parser.add_argument("--train-max-sample-id", type=int, default=65)
    return parser.parse_args()


def build_train_val_splits(
    dataset_dir: Path,
    train_min_sample_id: int,
    train_max_sample_id: int,
    val_ratio: float,
    seed: int,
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

    train_idx, val_idx = train_test_split(
        np.arange(len(train_y)),
        test_size=val_ratio,
        stratify=train_y,
        random_state=seed,
    )

    splits = {
        "train": (train_x[train_idx], train_y[train_idx]),
        "val": (train_x[val_idx], train_y[val_idx]),
    }
    split_summary = {
        "train_source": summarize_split(train_y, train_infos),
        "train": summarize_split(train_y[train_idx], [train_infos[i] for i in train_idx]),
        "val": summarize_split(train_y[val_idx], [train_infos[i] for i in val_idx]),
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

    loaders = {
        name: DataLoader(
            LPBFDataset(split_x, split_y, mean=mean, std=std),
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=True,
        )
        for name, (split_x, split_y) in splits.items()
    }
    return loaders, mean, std


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits, split_summary = build_train_val_splits(
        dataset_dir=args.dataset_dir,
        train_min_sample_id=args.train_min_sample_id,
        train_max_sample_id=args.train_max_sample_id,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    for split_name, (_, split_y) in splits.items():
        print(
            f"{split_name}: total={len(split_y)}, "
            f"label0={int(np.sum(split_y == 0))}, label1={int(np.sum(split_y == 1))}"
        )

    loaders, mean, std = create_dataloaders(
        splits=splits,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    sample_shape = splits["train"][0].shape[1:]
    input_channels = sample_shape[0]
    input_size = (sample_shape[1], sample_shape[2])
    num_classes = int(max(np.max(splits["train"][1]), np.max(splits["val"][1]))) + 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GBZ(
        input_channels=input_channels,
        num_classes=num_classes,
        latent_dim=args.latent_dim,
        input_size=input_size,
        dim_h=args.dim_h,
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6,
    )

    log_path = args.output_dir / "deepbayes_train.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("DeepBayes GBZ training log (LPBF)\n\n")
        f.write(f"train_sample_id_range: [{args.train_min_sample_id}, {args.train_max_sample_id}]\n")
        f.write(json.dumps(split_summary, ensure_ascii=False, indent=2))
        f.write("\n\n")

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, loaders["train"], device, args.beta, optimizer=optimizer)
        val_loss = run_epoch(model, loaders["val"], device, args.beta, optimizer=None)
        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr_now})
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | lr={lr_now:.6f}")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | lr={lr_now:.6f}\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state.")

    model.load_state_dict(best_state)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "mean": mean,
        "std": std,
        "input_channels": input_channels,
        "input_size": input_size,
        "num_classes": num_classes,
        "latent_dim": args.latent_dim,
        "dim_h": args.dim_h,
        "beta": args.beta,
        "best_val_loss": best_val_loss,
        "split_summary": split_summary,
        "args": vars(args),
    }
    torch.save(checkpoint, args.output_dir / "final_model.pt")

    with open(args.output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"\nBest val loss: {best_val_loss:.6f}")
    print(f"Saved model to {args.output_dir / 'final_model.pt'}")


if __name__ == "__main__":
    main()
