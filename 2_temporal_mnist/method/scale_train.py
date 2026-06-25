"""
Train a conditional VAE with standard ELBO objective (not beta-VAE):
    loss = sum MSE(recon, x) + KL(q(z|x,c) || p(z))
Architecture: cvae_train.CVAE, MSE reconstruction for consistency with scale_classifier.

Outputs:
  models/scale_last.pt  — weights after the final epoch only (no best-checkpoint save)

Figures / metrics use scale_* prefixes so cvae_train outputs are not overwritten.

Usage:
    python scale_train.py
    python scale_train.py --epochs 500
"""

import argparse
import os

import torch
import torch.utils.data
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from cvae_train import CVAE, TemporalMNISTDataset, one_hot


def loss_function_mse(recon_x, x, mu, logvar):
    """Standard CVAE ELBO loss (single batch scalar): MSE sum + KL sum."""
    mse = F.mse_loss(recon_x.view(-1, 784), x.view(-1, 784), reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + kld


def eval_loss(model, loader, device):
    total_loss = 0.0
    with torch.no_grad():
        for data, labels in loader:
            data, labels = data.to(device), labels.to(device)
            labels = one_hot(labels, model.class_size)
            recon_batch, mu, logvar = model(data, labels)
            total_loss += loss_function_mse(recon_batch, data, mu, logvar).item()
    return total_loss / len(loader.dataset)


def save_reconstruction(model, loader, device, epoch, out_dir):
    with torch.no_grad():
        data, labels = next(iter(loader))
        data, labels = data.to(device), labels.to(device)
        labels = one_hot(labels, model.class_size)
        recon_batch, _, _ = model(data, labels)
        n = min(data.size(0), 5)
        comparison = torch.cat([data[:n], recon_batch.view(-1, 1, 28, 28)[:n]])
        os.makedirs(out_dir, exist_ok=True)
        save_image(
            comparison.cpu(),
            os.path.join(out_dir, f"scale_reconstruction_{epoch:04d}.png"),
            nrow=n,
        )


def main():
    parser = argparse.ArgumentParser(description="Standard MSE CVAE for scale_classifier")
    parser.add_argument("--train-data", type=str, default="data/temporal_mnist_train.pt")
    parser.add_argument("--test-data", type=str, default="data/temporal_mnist_test.pt")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1024 * 8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--latent", type=int, default=16)
    parser.add_argument("--class-size", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--samples-per-class", type=int, default=4)
    parser.add_argument("--save-interval", type=int, default=50, help="Save recon/sample every N epochs")
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--fig-dir", type=str, default="figures")
    parser.add_argument("--metrics-path", type=str, default="figures/scale_metrics_raw.txt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    full_train = TemporalMNISTDataset(args.train_data)
    n_val = int(len(full_train) * args.val_ratio)
    n_train = len(full_train) - n_val
    train_set, val_set = torch.utils.data.random_split(
        full_train, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=1, pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=1, pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        TemporalMNISTDataset(args.test_data),
        batch_size=args.batch_size, shuffle=False,
        num_workers=1, pin_memory=torch.cuda.is_available(),
    )

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    model = CVAE(28 * 28, args.latent, args.class_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5,
    )

    print(f"Device={device} | standard CVAE: MSE + KL (no beta weighting) | latent={args.latent}")
    print(f"train={n_train} val={n_val} epochs={args.epochs}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            labels = one_hot(labels, args.class_size)
            recon_batch, mu, logvar = model(data, labels)
            optimizer.zero_grad()
            loss = loss_function_mse(recon_batch, data, mu, logvar)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()
        train_loss /= n_train

        model.eval()
        val_loss = eval_loss(model, val_loader, device)
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:4d} | train {train_loss:.4f} | val {val_loss:.4f} | lr {lr_now:.6f}")
        with open(args.metrics_path, "a") as f:
            f.write(f"Epoch {epoch:04d} train: {train_loss:.4f} val: {val_loss:.4f} LR: {lr_now:.6f}\n")

        if epoch % args.save_interval == 0:
            save_reconstruction(model, test_loader, device, epoch, args.fig_dir)
            with torch.no_grad():
                c = torch.eye(args.class_size, args.class_size, device=device).repeat_interleave(
                    args.samples_per_class, dim=0,
                )
                z = torch.randn(args.class_size * args.samples_per_class, args.latent, device=device)
                sample = model.decode(z, c).cpu()
                save_image(
                    sample.view(-1, 1, 28, 28),
                    os.path.join(args.fig_dir, f"scale_sample_{epoch:04d}.png"),
                    nrow=args.samples_per_class,
                )

    final_path = os.path.join(args.model_dir, "scale_last.pt")
    torch.save(model.state_dict(), final_path)
    print(f"Done. Saved final weights → {final_path}")
    print("Evaluate with: python scale_classifier.py --model models/scale_last.pt")


if __name__ == "__main__":
    main()
