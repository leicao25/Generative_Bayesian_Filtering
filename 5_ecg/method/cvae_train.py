"""
Conditional VAE (CVAE) for MIT-BIH / AAMI ECG beat classification.

Architecture
------------
Encoder  q(z | x, y):
  Class one-hot c is broadcast as spatial channels and concatenated with x:
      (bs, 1, 280)  →  cat([x, c_broadcast])  →  (bs, 1+class_size, 280)
  Three Conv1D blocks with BatchNorm + ELU + Dropout, then two FC layers → (μ, logσ²)

Decoder  p(x | z, y):
  [z ‖ c]  →  two FC layers → reshape  →  three ConvTranspose1D blocks → (bs, 1, 280)
  No final sigmoid (ECG signals are z-score normalised, not in [0, 1])

Encoder spatial summary  (k=4, s=2, p=1 halves; k=3, s=2, p=1 gives ⌈L/2⌉):
  (bs, 6, 280) → (bs, 64, 140) → (bs, 128, 70) → (bs, 256, 35) → flatten 8960

Decoder (ConvTranspose1d k=4, s=2, p=1 doubles length):
  (bs, 256, 35) → (bs, 128, 70) → (bs, 64, 140) → (bs, 1, 280)

Training
--------
  -ELBO = MSE(recon, x)  +  beta * KL( q(z|x,y) || p(z) )
  Best-val-loss checkpoint saved as  models/cvae_best.pt
  Reconstruction figures every --save-interval epochs to  figures/cvae/
"""

import argparse
import os

import numpy as np
import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nn_train import MITBIHDataset, CLASS_NAMES, NUM_CLASSES

CLASS_COLORS = ['#2196F3', '#4CAF50', '#F44336', '#FF9800', '#9C27B0']


def one_hot(labels: torch.Tensor, class_size: int) -> torch.Tensor:
    return F.one_hot(labels, class_size).float()


# ── Model ─────────────────────────────────────────────────────────────────────

class CVAE(nn.Module):
    """
    Conditional VAE for 1-D ECG beats (280 samples, 5 AAMI classes).

    Encoder : broadcasts class one-hot as extra spatial channels (channel-conditioning)
    Decoder : concatenates class one-hot with z  (latent-conditioning)
    """

    def __init__(self, signal_len: int = 280, latent_size: int = 16,
                 class_size: int = NUM_CLASSES):
        super().__init__()
        self.signal_len  = signal_len
        self.class_size  = class_size
        self.latent_size = latent_size

        # ── Encoder ───────────────────────────────────────────────────────────
        # Input: (bs, 1 + class_size, 280)  [class broadcast as channels]
        self.enc_conv1  = nn.Conv1d(1 + class_size, 64,  4, stride=2, padding=1)  # 140
        self.enc_bn1    = nn.BatchNorm1d(64)
        self.dropout1   = nn.Dropout(0.1)
        self.enc_conv2  = nn.Conv1d(64,  128, 4, stride=2, padding=1)             # 70
        self.enc_bn2    = nn.BatchNorm1d(128)
        self.dropout2   = nn.Dropout(0.1)
        self.enc_conv3  = nn.Conv1d(128, 256, 3, stride=2, padding=1)             # 35
        self.enc_bn3    = nn.BatchNorm1d(256)
        self.dropout3   = nn.Dropout(0.1)
        self.enc_flatten   = nn.Flatten()
        self.enc_fc1       = nn.Linear(256 * 35, 512)
        self.enc_fc2       = nn.Linear(512, 256)
        self.enc_fc_mu     = nn.Linear(256, latent_size)
        self.enc_fc_logvar = nn.Linear(256, latent_size)

        # ── Decoder ───────────────────────────────────────────────────────────
        # Input: [z ‖ c]  →  (bs, latent_size + class_size)
        self.dec_fc1      = nn.Linear(latent_size + class_size, 512)
        self.dec_fc2      = nn.Linear(512, 256 * 35)
        self.dec_unflatten = nn.Unflatten(dim=1, unflattened_size=(256, 35))
        self.dec_deconv1  = nn.ConvTranspose1d(256, 128, 4, stride=2, padding=1)  # 70
        self.dec_deconv2  = nn.ConvTranspose1d(128, 64,  4, stride=2, padding=1)  # 140
        self.dec_deconv3  = nn.ConvTranspose1d(64,  1,   4, stride=2, padding=1)  # 280

        self.elu = nn.ELU()

    def encode(self, x: torch.Tensor, c: torch.Tensor):
        """
        x : (bs, 1, 280)
        c : (bs, class_size)  one-hot
        """
        bs   = x.size(0)
        c_sig = c[:, :, None].expand(bs, self.class_size, self.signal_len)
        x    = torch.cat([x, c_sig], dim=1)            # (bs, 1+class_size, 280)
        h    = self.dropout1(self.elu(self.enc_bn1(self.enc_conv1(x))))
        h    = self.dropout2(self.elu(self.enc_bn2(self.enc_conv2(h))))
        h    = self.dropout3(self.elu(self.enc_bn3(self.enc_conv3(h))))
        h    = self.enc_flatten(h)                      # (bs, 256*35)
        h    = self.elu(self.enc_fc1(h))
        h    = self.elu(self.enc_fc2(h))
        return self.enc_fc_mu(h), self.enc_fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        z : (bs, latent_size)
        c : (bs, class_size)  one-hot (or soft)
        Returns (bs, 1, 280)
        """
        zc = torch.cat([z, c], dim=1)
        h  = self.elu(self.dec_fc1(zc))
        h  = self.elu(self.dec_fc2(h))
        h  = self.dec_unflatten(h)                      # (bs, 256, 35)
        h  = self.elu(self.dec_deconv1(h))
        h  = self.elu(self.dec_deconv2(h))
        return self.dec_deconv3(h)                       # (bs, 1, 280)

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        mu, logvar = self.encode(x, c)
        z          = self.reparameterize(mu, logvar)
        recon_x    = self.decode(z, c)
        return recon_x, mu, logvar


# ── Loss ──────────────────────────────────────────────────────────────────────

def loss_function(recon_x: torch.Tensor, x: torch.Tensor,
                  mu: torch.Tensor, logvar: torch.Tensor,
                  beta: float = 1.0) -> torch.Tensor:
    """MSE reconstruction + beta * KL, summed over batch."""
    mse = F.mse_loss(recon_x.view(-1, 280), x.view(-1, 280), reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + beta * kld


def eval_loss(model: CVAE, loader: DataLoader,
              device: torch.device, beta: float) -> float:
    total = 0.0
    model.eval()
    with torch.no_grad():
        for beats, labels in loader:
            beats, labels = beats.to(device), labels.to(device)
            c = one_hot(labels, model.class_size)
            recon, mu, logvar = model(beats, c)
            total += loss_function(recon, beats, mu, logvar, beta).item()
    return total / len(loader.dataset)


# ── Reconstruction visualisation ──────────────────────────────────────────────

def save_reconstruction(model: CVAE, loader: DataLoader,
                        device: torch.device, epoch: int,
                        out_dir: str, n_ex: int = 3) -> None:
    """Collect n_ex beats per class, reconstruct with deterministic z=μ, plot as grid."""
    model.eval()
    class_beats: dict[int, list[torch.Tensor]] = {}
    with torch.no_grad():
        for beats, labels in loader:
            for i in range(beats.size(0)):
                cls = int(labels[i].item())
                if cls not in class_beats:
                    class_beats[cls] = []
                if len(class_beats[cls]) < n_ex:
                    class_beats[cls].append(beats[i])   # (1, 280)
            if (len(class_beats) == NUM_CLASSES
                    and all(len(v) >= n_ex for v in class_beats.values())):
                break

    found = sorted(class_beats.keys())
    for cls in found:                                   # pad if a class has < n_ex samples
        while len(class_beats[cls]) < n_ex:
            class_beats[cls].append(class_beats[cls][-1].clone())

    all_x, all_c_idx = [], []
    for cls in found:
        for ex in class_beats[cls]:
            all_x.append(ex)
            all_c_idx.append(cls)

    x_batch = torch.stack(all_x).to(device)            # (n_found*n_ex, 1, 280)
    c_batch = one_hot(torch.tensor(all_c_idx, device=device), model.class_size)
    with torch.no_grad():
        mu, _ = model.encode(x_batch, c_batch)
        recon  = model.decode(mu, c_batch)

    x_np     = x_batch.squeeze(1).cpu().numpy()        # (n_found*n_ex, 280)
    recon_np = recon.squeeze(1).cpu().numpy()
    t        = np.arange(model.signal_len)

    n_rows = len(found)
    fig, axes = plt.subplots(n_rows, n_ex,
                             figsize=(4 * n_ex, n_rows * 2.0),
                             sharex=True, squeeze=False)
    fig.suptitle(f"CVAE  |  Original vs Reconstructed  (epoch {epoch})",
                 fontsize=12, fontweight="bold")

    for col in range(n_ex):
        axes[0, col].set_title(f"Example {col + 1}", fontsize=9)

    for row, cls in enumerate(found):
        color = CLASS_COLORS[cls]
        for col in range(n_ex):
            ax  = axes[row, col]
            idx = row * n_ex + col
            ax.plot(t, x_np[idx],     color=color, linewidth=1.0,
                    label="Original"      if col == 0 else "_nolegend_")
            ax.plot(t, recon_np[idx], color=color, linewidth=1.0,
                    linestyle="--", alpha=0.7,
                    label="Reconstructed" if col == 0 else "_nolegend_")
            ax.axvline(99, color="gray", linewidth=0.6, linestyle=":", alpha=0.6)
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(CLASS_NAMES[cls], fontsize=11, fontweight="bold", color=color)
                ax.legend(fontsize=7, loc="upper right", framealpha=0.5)
            if row == n_rows - 1:
                ax.set_xlabel("Sample index", fontsize=8)

    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"cvae_recon_{epoch:04d}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Reconstruction saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CVAE (Conv1D) on MIT-BIH AAMI ECG beats"
    )
    parser.add_argument("--train-data",    type=str,   default="dataset/mitbih_train.npz")
    parser.add_argument("--test-data",     type=str,   default="dataset/mitbih_test.npz")
    parser.add_argument("--epochs",        type=int,   default=500)
    parser.add_argument("--batch-size",    type=int,   default=1024)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--latent",        type=int,   default=32)
    parser.add_argument("--beta",          type=float, default=0.9)
    parser.add_argument("--val-ratio",     type=float, default=0.1)
    parser.add_argument("--save-interval", type=int,   default=50)
    parser.add_argument("--model-dir",     type=str,   default="models")
    parser.add_argument("--results-dir",   type=str,   default="results")
    parser.add_argument("--fig-dir",       type=str,   default="figures/cvae")
    parser.add_argument("--seed",          type=int,   default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    full_train = MITBIHDataset(args.train_data)
    n_val   = int(len(full_train) * args.val_ratio)
    n_train = len(full_train) - n_val
    train_set, val_set = torch.utils.data.random_split(
        full_train, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True,  num_workers=2, pin_memory=pin)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size,
                              shuffle=False, num_workers=2, pin_memory=pin)
    test_loader  = DataLoader(MITBIHDataset(args.test_data),
                              batch_size=args.batch_size,
                              shuffle=False, num_workers=2, pin_memory=pin)

    os.makedirs(args.model_dir,   exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    model = CVAE(signal_len=280, latent_size=args.latent,
                 class_size=NUM_CLASSES).to(device)
    print(f"Device    : {device}")
    print(f"Train/Val : {n_train:,} / {n_val:,}  |  "
          f"latent={args.latent}  beta={args.beta}  epochs={args.epochs}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5,
    )

    metrics_path  = os.path.join(args.results_dir, "cvae_train_metrics.txt")
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for beats, labels in train_loader:
            beats, labels = beats.to(device), labels.to(device)
            c = one_hot(labels, NUM_CLASSES)
            recon, mu, logvar = model(beats, c)
            optimizer.zero_grad()
            loss = loss_function(recon, beats, mu, logvar, args.beta)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()
        train_loss /= n_train

        val_loss = eval_loss(model, val_loader, device, args.beta)
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:4d}/{args.epochs} | "
              f"train {train_loss:.4f} | val {val_loss:.4f} | lr {lr_now:.2e}")
        with open(metrics_path, "a") as f:
            f.write(f"epoch={epoch:04d} train={train_loss:.4f} "
                    f"val={val_loss:.4f} lr={lr_now:.2e}\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(),
                       os.path.join(args.model_dir, "cvae_best.pt"))

        if epoch % args.save_interval == 0:
            save_reconstruction(model, test_loader, device, epoch, args.fig_dir)

    torch.save(model.state_dict(),
               os.path.join(args.model_dir, f"cvae_epoch{args.epochs}.pt"))
    print(f"\nBest val loss : {best_val_loss:.4f}  →  models/cvae_best.pt")
    print(f"Final model   →  models/cvae_epoch{args.epochs}.pt")
    print("Evaluate with : python cvae_classifier.py --model models/cvae_best.pt")


if __name__ == "__main__":
    main()
