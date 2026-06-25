"""
1D conditional VAE for (x, y) stored in Gaussian_mixture_data.npy — same training
pattern as cvae.py (encode / reparameterize / decode, recon + β·KLD), MLP instead of Conv.

Prerequisite: run data_generation.py once so Gaussian_mixture_data.npy exists next to
this script (or pass --data path).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, random_split


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = SCRIPT_DIR / "Gaussian_mixture_data.npy"
FIG_DIR = SCRIPT_DIR / "figure"
MODEL_DIR = SCRIPT_DIR / "models"

# For overlay PDF in figures — keep in sync with data_generation.py if you change mus.
MU0, SIG0 = 1.0, 1.5
MU1, SIG1 = 4.0, 1.5


def one_hot(labels: torch.Tensor, class_size: int) -> torch.Tensor:
    targets = torch.zeros(labels.size(0), class_size, device=labels.device, dtype=torch.float32)
    targets.scatter_(1, labels.view(-1, 1).long(), 1.0)
    return targets


class GaussianMixtureNPYDataset(Dataset):
    """Rows: [x, y] with y in {0, 1}."""

    def __init__(self, npy_path: Path):
        arr = np.load(npy_path)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Expected (N, 2) array from {npy_path}, got {arr.shape}")
        self.x = arr[:, 0].astype(np.float32)
        self.y = arr[:, 1].astype(np.int64)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx : idx + 1], self.y[idx]


class CVAE1D(nn.Module):
    """Scalar x, class_size-way one-hot condition."""

    def __init__(self, latent_size: int = 8, class_size: int = 2, hidden: int = 64):
        super().__init__()
        self.latent_size = latent_size
        self.class_size = class_size
        in_dim = 1 + class_size
        drop = 0.1
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Dropout(drop),


        )
        self.fc_mu = nn.Linear(hidden, latent_size)
        self.fc_logvar = nn.Linear(hidden, latent_size)
        self.dec = nn.Sequential(
            nn.Linear(latent_size + class_size, hidden),
            nn.ELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Dropout(drop),



            nn.Linear(hidden, 1),
        )

    def encode(self, x: torch.Tensor, c: torch.Tensor):
        h = self.enc(torch.cat([x, c], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.dec(torch.cat([z, c], dim=1))

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, c)
        return recon_x, mu, logvar


def loss_function(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
):
    recon_x = recon_x.view(-1, 1)
    x = x.view(-1, 1)
    mse = F.mse_loss(recon_x, x, reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + beta * kld


def _gaussian_pdf(xs: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((xs - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


@torch.no_grad()
def sample_conditional(model: CVAE1D, device: torch.device, n: int, class_idx: int) -> np.ndarray:
    model.eval()
    z = torch.randn(n, model.latent_size, device=device)
    c = torch.zeros(n, model.class_size, device=device)
    c[:, class_idx] = 1.0
    out = model.decode(z, c).cpu().numpy().reshape(-1)
    return out


def plot_hist_vs_pdf(
    samples0: np.ndarray,
    samples1: np.ndarray,
    out_path: Path,
    range_x: float = 5.0,
):
    lo = min(MU0, MU1) - range_x
    hi = max(MU0, MU1) + range_x
    xs = np.linspace(lo, hi, 500)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(samples0, bins=100, density=True, alpha=0.45, color="green", label="gen y=0")
    ax.hist(samples1, bins=100, density=True, alpha=0.45, color="C0", label="gen y=1")
    ax.plot(xs, _gaussian_pdf(xs, MU0, SIG0), "g-", lw=2, label="pdf y=0")
    ax.plot(xs, _gaussian_pdf(xs, MU1, SIG1), color="C0", lw=2, label="pdf y=1")
    ax.set_xlabel("x")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to Gaussian_mixture_data.npy")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--latent", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-gen", type=int, default=5000, help="Samples per class for saved npy / figure")
    parser.add_argument(
        "--beta",
        type=float,
        default=0.01,
    )
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(
            f"{args.data} not found. Run data_generation.py first or pass --data."
        )

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  beta={args.beta}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    full_ds = GaussianMixtureNPYDataset(args.data)
    n_val = max(1, int(len(full_ds) * args.val_frac))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    class_size = 2
    model = CVAE1D(latent_size=args.latent, class_size=class_size, hidden=args.hidden).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")
    best_path = MODEL_DIR / "cvae1d_gaussian_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            c = one_hot(y, class_size)
            recon, mu, logvar = model(x, c)
            loss = loss_function(recon, x, mu, logvar, beta=args.beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                c = one_hot(y, class_size)
                recon, mu, logvar = model(x, c)
                val_loss += loss_function(recon, x, mu, logvar, beta=args.beta).item()

        train_loss /= n_train
        val_loss /= n_val
        print(f"Epoch {epoch:03d}  train_loss/n: {train_loss:.4f}  val_loss/n: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)

    print(f"Saved best model to {best_path} (val_loss/n: {best_val:.4f})")

    # Load best for sampling
    model.load_state_dict(torch.load(best_path, map_location=device))
    s0 = sample_conditional(model, device, args.n_gen, 0)
    s1 = sample_conditional(model, device, args.n_gen, 1)
    gen_path = SCRIPT_DIR / "Gaussian_mixture_cvae1d_generated.npy"
    stacked = np.column_stack(
        (np.concatenate([s0, s1]), np.concatenate([np.zeros(len(s0)), np.ones(len(s1))]))
    )
    np.save(gen_path, stacked.astype(np.float32))
    print(f"Saved generated (x, y) to {gen_path}, shape {stacked.shape}")

    plot_hist_vs_pdf(s0, s1, FIG_DIR / "cvae1d_vs_pdf.png")
    plot_hist_vs_pdf(s0, s1, FIG_DIR / "cvae1d_vs_pdf.pdf")
    print(f"Saved figure to {FIG_DIR / 'cvae1d_vs_pdf.png'}")


if __name__ == "__main__":
    main()
