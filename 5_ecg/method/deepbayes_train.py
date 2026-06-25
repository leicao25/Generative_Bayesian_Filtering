"""
DeepBayes GBZ (model F) adapted for MIT-BIH / AAMI ECG beat classification.

GBZ-F trains a conditional VAE with an auxiliary p(y|z) classification head:
  Encoder  : q(z | x, y)  — 1D-CNN on x (280-sample beat) conditioned on one-hot y
  Decoder  : p(x | z)     — 1D-deconv generator  (unconditional; no class input)
  Class head: p(y | z)    — MLP(z) → logit_y

Training ELBO:
  L = E_q[ log p(x|z) + log p(y|z) ] - KL( q(z|x,y) || p(z) )

Encoder spatial summary (MaxPool ×3):
  (B,  1, 280) → (B, 32, 140) → (B, 64, 70) → (B, 128, 35) → flatten 4480

Decoder (ConvTranspose, k=4,s=2,p=1 doubles length):
  (B, 128, 35) → (B, 64, 70) → (B, 32, 140) → (B, 1, 280)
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
from scale_train import one_hot

CLASS_COLORS = ['#2196F3', '#4CAF50', '#F44336', '#FF9800', '#9C27B0']


# ── Model ─────────────────────────────────────────────────────────────────────

class GBZ(nn.Module):
    """
    GBZ model F for 1-D ECG beats (signal_len=280, 5 AAMI classes).

    q(z|x,y) : Conv1D feature extractor  +  FC([features, y_onehot]) → (μ, logσ²)
    p(x|z)   : FC + ConvTranspose1D  → x̂ ∈ ℝ^280  (no sigmoid; z-score target)
    p(y|z)   : MLP  → logit_y ∈ ℝ^class_size
    """

    def __init__(self, class_size: int = NUM_CLASSES, latent_size: int = 64,
                 dim_h: int = 256, signal_len: int = 280):
        super().__init__()
        self.class_size  = class_size
        self.latent_size = latent_size
        self.signal_len  = signal_len

        # ── Encoder CNN ───────────────────────────────────────────────────────
        self.enc_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),     # (B, 32, 280)
            nn.BatchNorm1d(32), nn.ELU(inplace=True),
            nn.MaxPool1d(2),                                 # (B, 32, 140)
            nn.Conv1d(32, 64, kernel_size=5, padding=2),    # (B, 64, 140)
            nn.BatchNorm1d(64), nn.ELU(inplace=True),
            nn.MaxPool1d(2),                                 # (B, 64,  70)
            nn.Conv1d(64, 128, kernel_size=3, padding=1),   # (B,128,  70)
            nn.BatchNorm1d(128), nn.ELU(inplace=True),
            nn.MaxPool1d(2),                                 # (B,128,  35)
        )
        self.enc_flat   = nn.Flatten()                       # (B, 4480)
        self.enc_fc_fea = nn.Linear(128 * 35, dim_h)

        # ── Encoder head: [features ‖ y_onehot] → (μ, logσ²) ────────────────
        self.enc_fc_mu     = nn.Linear(dim_h + class_size, latent_size)
        self.enc_fc_logvar = nn.Linear(dim_h + class_size, latent_size)

        # ── Decoder p(x|z) ────────────────────────────────────────────────────
        self.dec_fc = nn.Linear(latent_size, 128 * 35)
        # ConvTranspose1d  k=4, s=2, p=1 doubles length: 35→70→140→280
        self.dec_deconv = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),  # 70
            nn.BatchNorm1d(64), nn.ELU(inplace=True),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),   # 140
            nn.BatchNorm1d(32), nn.ELU(inplace=True),
            nn.ConvTranspose1d(32,  1, kernel_size=4, stride=2, padding=1),   # 280
        )

        # ── Classification head p(y|z) ────────────────────────────────────────
        self.pyz = nn.Sequential(
            nn.Linear(latent_size, dim_h),
            nn.ELU(inplace=True),
            nn.Linear(dim_h, class_size),
        )

    def encode(self, x: torch.Tensor, c: torch.Tensor):
        """x: (N,1,280)  c: (N,class_size) one-hot"""
        fea   = F.elu(self.enc_fc_fea(self.enc_flat(self.enc_conv(x))))
        fea_c = torch.cat([fea, c], dim=1)
        return self.enc_fc_mu(fea_c), self.enc_fc_logvar(fea_c)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: (N, latent_size) → (N, 1, 280)"""
        h = F.elu(self.dec_fc(z)).view(-1, 128, 35)
        return self.dec_deconv(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        mu, logvar = self.encode(x, c)
        z          = self.reparameterize(mu, logvar)
        recon_x    = self.decode(z)
        logit_y    = self.pyz(z)
        return recon_x, logit_y, mu, logvar


# ── Loss ──────────────────────────────────────────────────────────────────────

def loss_function(recon_x: torch.Tensor, x: torch.Tensor,
                  logit_y: torch.Tensor, y_idx: torch.Tensor,
                  mu: torch.Tensor, logvar: torch.Tensor,
                  beta: float = 1.0) -> torch.Tensor:
    """
    -ELBO = MSE(recon, x)  +  CE(logit_y, y)  +  beta * KL
    x and recon_x : (B, 1, 280)
    """
    mse = F.mse_loss(recon_x.view(-1, 280), x.view(-1, 280), reduction='sum')
    ce  = F.cross_entropy(logit_y, y_idx, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + ce + beta * kld


def eval_loss(model: GBZ, loader: DataLoader,
              device: torch.device, beta: float = 1.0) -> float:
    total = 0.0
    model.eval()
    with torch.no_grad():
        for beats, labels in loader:
            x = beats.to(device)
            c = one_hot(labels.to(device), model.class_size)
            recon_x, logit_y, mu, logvar = model(x, c)
            total += loss_function(recon_x, x, logit_y,
                                   labels.to(device), mu, logvar, beta).item()
    return total / len(loader.dataset)


# ── Reconstruction visualisation ──────────────────────────────────────────────

def save_reconstruction(model: GBZ, loader: DataLoader,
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
    for cls in found:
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
        recon  = model.decode(mu)                       # GBZ decoder takes only z

    x_np     = x_batch.squeeze(1).cpu().numpy()
    recon_np = recon.squeeze(1).cpu().numpy()
    t        = np.arange(model.signal_len)

    n_rows = len(found)
    fig, axes = plt.subplots(n_rows, n_ex,
                             figsize=(4 * n_ex, n_rows * 2.0),
                             sharex=True, squeeze=False)
    fig.suptitle(f"DeepBayes GBZ  |  Original vs Reconstructed  (epoch {epoch})",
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
    path = os.path.join(out_dir, f"deepbayes_recon_{epoch:04d}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Reconstruction saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DeepBayes GBZ on MIT-BIH AAMI ECG beats"
    )
    parser.add_argument("--train-data",    type=str,   default="dataset/mitbih_train.npz")
    parser.add_argument("--test-data",     type=str,   default="dataset/mitbih_test.npz")
    parser.add_argument("--epochs",        type=int,   default=500)
    parser.add_argument("--batch-size",    type=int,   default=1024)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--latent",        type=int,   default=64)
    parser.add_argument("--dim-h",         type=int,   default=256)
    parser.add_argument("--beta",          type=float, default=1.0)
    parser.add_argument("--val-ratio",     type=float, default=0.2)
    parser.add_argument("--save-interval", type=int,   default=50)
    parser.add_argument("--model-dir",     type=str,   default="models")
    parser.add_argument("--results-dir",   type=str,   default="results")
    parser.add_argument("--fig-dir",       type=str,   default="figures/deepbayes")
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

    model = GBZ(class_size=NUM_CLASSES, latent_size=args.latent,
                dim_h=args.dim_h).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5,
    )

    print(f"Device    : {device}")
    print(f"Train/Val : {n_train:,} / {n_val:,}  |  "
          f"latent={args.latent}  dim_h={args.dim_h}  "
          f"beta={args.beta}  epochs={args.epochs}")

    metrics_path = os.path.join(args.results_dir, "deepbayes_train_metrics.txt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for beats, labels in train_loader:
            x = beats.to(device)                        # (B, 1, 280)
            c = one_hot(labels.to(device), NUM_CLASSES)
            optimizer.zero_grad()
            recon_x, logit_y, mu, logvar = model(x, c)
            loss = loss_function(recon_x, x, logit_y,
                                 labels.to(device), mu, logvar, args.beta)
            loss.backward()
            total_loss += loss.detach().item()
            optimizer.step()

        avg_train = total_loss / n_train
        avg_val   = eval_loss(model, val_loader, device, args.beta)
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:4d}/{args.epochs} | "
              f"train {avg_train:.4f} | val {avg_val:.4f} | lr {lr_now:.2e}")
        with open(metrics_path, "a") as f:
            f.write(f"epoch={epoch:04d} train={avg_train:.4f} "
                    f"val={avg_val:.4f} lr={lr_now:.2e}\n")

        if epoch % args.save_interval == 0:
            save_reconstruction(model, test_loader, device, epoch, args.fig_dir)

    final_path = os.path.join(args.model_dir, f"deepbayes_epoch{args.epochs}.pt")
    torch.save(model.state_dict(), final_path)
    print(f"\nModel saved → {final_path}")
    print(f"Evaluate with: python deepbayes_classifier.py --model {final_path}")


if __name__ == "__main__":
    main()
