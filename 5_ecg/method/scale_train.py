"""
Train a Conditional VAE (ECGCVAE) on MIT-BIH / AAMI beat data.

Generative model:  P(x | c)  where x ∈ ℝ^280 (z-score normalised beat)
                              and   c ∈ {N, S, V, F, Q}  (one-hot, dim=5).

Loss = MSE(recon, x)  +  KL( q(z|x,c) ‖ p(z) )   [standard ELBO, no beta]

The trained model is used by scale_classifier.py for max-ELBO classification:
    ŷ = argmax_c  ELBO(x, c)

Outputs
-------
  models/scale_last.pt          — final weights
  results/scale_metrics.txt     — per-epoch train/val loss
  results/scale_recon_<ep>.png  — reconstruction plot every --save-interval epochs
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


# ── Model ─────────────────────────────────────────────────────────────────────

class ECGCVAE(nn.Module):
    """
    Conditional VAE for 1-D ECG beats.

    Encoder : [x (280) ‖ c (5)]  →  FC(dim_h) → FC(dim_h//2)  →  μ, log σ²  ∈ ℝ^latent
    Decoder : [z (latent) ‖ c (5)]  →  FC(dim_h//2) → FC(dim_h) → FC(280)

    Both x and x̂ are flat (dim=280); the MITBIHDataset returns [1,280] tensors,
    so callers must squeeze the channel dim before passing to this model.
    """

    def __init__(self, signal_len: int = 280, latent_size: int = 32,
                 class_size: int = NUM_CLASSES, dim_h: int = 256,
                 dropout: float = 0.0):
        super().__init__()
        self.signal_len  = signal_len
        self.latent_size = latent_size
        self.class_size  = class_size
        dim_h2 = dim_h // 2

        def _drop():
            return [nn.Dropout(dropout)] if dropout > 0.0 else []

        # ── Encoder ──────────────────────────────────────────────────────────
        self.enc_fc = nn.Sequential(
            nn.Linear(signal_len + class_size, dim_h),
            nn.ReLU(inplace=True),
            *_drop(),
            nn.Linear(dim_h, dim_h2),
            nn.ReLU(inplace=True),
            *_drop(),
        )
        self.fc_mu     = nn.Linear(dim_h2, latent_size)
        self.fc_logvar = nn.Linear(dim_h2, latent_size)

        # ── Decoder ──────────────────────────────────────────────────────────
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_size + class_size, dim_h2),
            nn.ReLU(inplace=True),
            *_drop(),
            nn.Linear(dim_h2, dim_h),
            nn.ReLU(inplace=True),
            *_drop(),
            nn.Linear(dim_h, signal_len),
        )

    def encode(self, x: torch.Tensor, c: torch.Tensor):
        h = self.enc_fc(torch.cat([x, c], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.dec_fc(torch.cat([z, c], dim=1))

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            return mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        return mu  # deterministic at eval time

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        mu, logvar = self.encode(x, c)
        z          = self.reparameterise(mu, logvar)
        return self.decode(z, c), mu, logvar


# ── Helpers ───────────────────────────────────────────────────────────────────

def one_hot(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    return torch.zeros(labels.size(0), num_classes,
                       device=labels.device).scatter_(1, labels.unsqueeze(1), 1.0)


def loss_function_mse(recon_x: torch.Tensor, x: torch.Tensor,
                      mu: torch.Tensor, logvar: torch.Tensor,
                      beta: float = 1.0) -> torch.Tensor:
    """CVAE ELBO loss (sum over batch): MSE + beta * KL."""
    mse = F.mse_loss(recon_x, x, reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + beta * kld


def eval_loss(model: ECGCVAE, loader: DataLoader,
              device: torch.device, beta: float = 1.0) -> float:
    total = 0.0
    model.eval()
    with torch.no_grad():
        for beats, labels in loader:
            x = beats.squeeze(1).to(device)           # [B, 280]
            c = one_hot(labels.to(device), model.class_size)
            recon, mu, logvar = model(x, c)
            total += loss_function_mse(recon, x, mu, logvar, beta).item()
    return total / len(loader.dataset)


CLASS_COLORS = ['#2196F3', '#4CAF50', '#F44336', '#FF9800', '#9C27B0']


def save_reconstruction(model: ECGCVAE, loader: DataLoader,
                        device: torch.device, epoch: int,
                        out_dir: str, n_ex: int = 3) -> None:
    """Collect n_ex beats per class, reconstruct with deterministic z=μ, plot as grid."""
    model.eval()
    class_x: dict[int, list[torch.Tensor]] = {}
    with torch.no_grad():
        for beats, labels in loader:
            for i in range(beats.size(0)):
                cls = int(labels[i].item())
                if cls not in class_x:
                    class_x[cls] = []
                if len(class_x[cls]) < n_ex:
                    class_x[cls].append(beats[i].squeeze(0))   # (280,)
            if (len(class_x) == NUM_CLASSES
                    and all(len(v) >= n_ex for v in class_x.values())):
                break

    found = sorted(class_x.keys())
    for cls in found:
        while len(class_x[cls]) < n_ex:
            class_x[cls].append(class_x[cls][-1].clone())

    all_x, all_c_idx = [], []
    for cls in found:
        for ex in class_x[cls]:
            all_x.append(ex)
            all_c_idx.append(cls)

    x_batch = torch.stack(all_x).to(device)            # (n_found*n_ex, 280)
    c_batch = one_hot(torch.tensor(all_c_idx, device=device), model.class_size)
    with torch.no_grad():
        mu, _ = model.encode(x_batch, c_batch)
        recon  = model.decode(mu, c_batch)

    x_np     = x_batch.cpu().numpy()
    recon_np = recon.cpu().numpy()
    t        = np.arange(model.signal_len)

    n_rows = len(found)
    fig, axes = plt.subplots(n_rows, n_ex,
                             figsize=(4 * n_ex, n_rows * 2.0),
                             sharex=True, squeeze=False)
    fig.suptitle(f"ECGCVAE  |  Original vs Reconstructed  (epoch {epoch})",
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
    save_path = os.path.join(out_dir, f"scale_recon_{epoch:04d}.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Reconstruction saved → {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train ECGCVAE on MIT-BIH AAMI beats")
    parser.add_argument("--train-data",     type=str,   default="dataset/mitbih_train.npz")
    parser.add_argument("--test-data",      type=str,   default="dataset/mitbih_test.npz")
    parser.add_argument("--epochs",         type=int,   default=500)
    parser.add_argument("--batch-size",     type=int,   default=1024)
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--latent",         type=int,   default=16,
                        help="Latent dimension z.")
    parser.add_argument("--dim-h",          type=int,   default=256,
                        help="Encoder/decoder hidden size. dim_h//2 is the inner size.")
    parser.add_argument("--beta",           type=float, default=1.0,
                        help="KL weight in ELBO: loss = MSE + beta * KL.")
    parser.add_argument("--dropout",        type=float, default=0.0,
                        help="Dropout rate inside encoder/decoder (0 = disabled).")
    parser.add_argument("--train-noise-std", type=float, default=0.0,
                        help="Std of Gaussian noise added to training beats (0 = disabled). "
                             "Noisy beat is used as both encoder input and reconstruction target.")
    parser.add_argument("--val-ratio",      type=float, default=0.2)
    parser.add_argument("--save-interval",  type=int,   default=50)
    parser.add_argument("--model-name",     type=str,   default="scale_l16_h256_bt1.0_lr1e3.pt",
                        help="Filename for saved model inside --model-dir.")
    parser.add_argument("--model-dir",      type=str,   default="models")
    parser.add_argument("--results-dir",    type=str,   default="results")
    parser.add_argument("--fig-dir",        type=str,   default="figures/scale")
    parser.add_argument("--seed",           type=int,   default=42)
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

    model     = ECGCVAE(signal_len=280, latent_size=args.latent,
                        class_size=NUM_CLASSES, dim_h=args.dim_h,
                        dropout=args.dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5,
    )

    print(f"Device     : {device}")
    print(f"Train/Val  : {n_train:,} / {n_val:,}  |  latent={args.latent}  "
          f"dim_h={args.dim_h}  beta={args.beta}  dropout={args.dropout}  "
          f"train_noise={args.train_noise_std}  epochs={args.epochs}")

    log_stem     = args.model_name.replace(".pt", "")
    metrics_path = os.path.join(args.results_dir, f"{log_stem}_train.txt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for beats, labels in train_loader:
            x = beats.squeeze(1).to(device)       # [B, 280]
            if args.train_noise_std > 0.0:
                x = x + torch.randn_like(x) * args.train_noise_std
            c = one_hot(labels.to(device), NUM_CLASSES)
            recon, mu, logvar = model(x, c)
            optimizer.zero_grad()
            loss = loss_function_mse(recon, x, mu, logvar, args.beta)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()

        train_loss /= n_train
        val_loss    = eval_loss(model, val_loader, device, args.beta)
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:4d}/{args.epochs} | "
              f"train {train_loss:.4f} | val {val_loss:.4f} | lr {lr_now:.2e}")
        with open(metrics_path, "a") as f:
            f.write(f"epoch={epoch:04d} train={train_loss:.4f} "
                    f"val={val_loss:.4f} lr={lr_now:.2e}\n")

        if epoch % args.save_interval == 0:
            save_reconstruction(model, test_loader, device, epoch, args.fig_dir)

    final_path = os.path.join(args.model_dir, args.model_name)
    torch.save(model.state_dict(), final_path)
    print(f"\nModel saved → {final_path}")
    print(f"Evaluate with: python scale_classifier.py --model {final_path}")


if __name__ == "__main__":
    main()
