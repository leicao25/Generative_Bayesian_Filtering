"""
1D MLP classifier for scalar x -> P(y=0), P(y=1).
Trains --n-seeds independent models (different weight-init seeds) and reports
mean ± std predictions across seeds, matching the error-bar format of cvae_classifier.py.

Outputs
-------
figure/label_cnn_prediction.png/.pdf   — errorbar plot vs analytic posterior
figure/cnn1d_gaussian_training_loss.png/.pdf — mean ± std loss curves
figure/label_cnn_prediction_softmax.npz
    xs          (n_x,)
    prob_cnn    (n_x, class_size)   mean across seeds  [backward-compat key]
    mean_c      (n_x, class_size)   same as prob_cnn
    var_c       (n_x, class_size)   variance across seeds
    all_probs   (n_seeds, n_x, class_size)
models/cnn1d_gaussian_seed{s}_best.pt  — best-val checkpoint per seed

If all seed checkpoints exist, main() loads them and skips training.
Use --retrain to force a full retrain.
models/cnn1d_gaussian_loss_history.npz — per-seed loss arrays
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from cvae_train import DEFAULT_DATA, GaussianMixtureNPYDataset
from cvae_classifier import (
    FIG_DIR,
    INFER_PALETTE,
    LINE_CLASS_COLOR,
    MU0,
    MU1,
    RANGE_X_REF,
    SIG0,
    SIG1,
    load_x_array,
    analytic_posterior_grid,
)

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR / "models"


# ── model ─────────────────────────────────────────────────────────────────────

def cross_entropy_with_onehot(logits: torch.Tensor, target_one_hot: torch.Tensor) -> torch.Tensor:
    log_p = F.log_softmax(logits, dim=1)
    return -(target_one_hot * log_p).sum(dim=1).mean()


class CNN1DClassifier(nn.Module):

    def __init__(self, hidden: int = 32, class_size: int = 2, dropout: float = 0.1):
        super().__init__()
        self.class_size = class_size
        self.body = nn.Sequential(
            nn.Linear(1,      hidden), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ELU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, class_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x), dim=1)


@torch.no_grad()
def predict_probs(model: CNN1DClassifier, device: torch.device,
                  xs: np.ndarray) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(xs.astype(np.float32)).unsqueeze(1).to(device)
    return model.probs(x).cpu().numpy()


def seed_checkpoint_path(seed: int) -> Path:
    return MODEL_DIR / f"cnn1d_gaussian_seed{seed}_best.pt"


def predict_from_checkpoint(
    seed: int,
    args: argparse.Namespace,
    xs: np.ndarray,
    device: torch.device,
    ckpt_path: Path | None = None,
) -> np.ndarray:
    ckpt_path = ckpt_path or seed_checkpoint_path(seed)
    model = CNN1DClassifier(
        hidden=args.hidden, class_size=args.class_size, dropout=args.dropout
    ).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    print(f"  [seed {seed}] loaded checkpoint -> {ckpt_path}")
    return predict_probs(model, device, xs)


# ── single-seed training ───────────────────────────────────────────────────────

def train_one_seed(
    seed: int,
    args: argparse.Namespace,
    train_ds: Dataset,
    val_ds: Dataset,
    xs: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, list[float], list[float]]:
    """Train one model with the given seed. Returns (prob_np, train_history, val_history)."""
    torch.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)

    model = CNN1DClassifier(
        hidden=args.hidden, class_size=args.class_size, dropout=args.dropout
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")
    best_state: dict | None = None
    train_history: list[float] = []
    val_history:   list[float] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_ce = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            y_oh = F.one_hot(y_b.long(), num_classes=args.class_size).float()
            loss = cross_entropy_with_onehot(model(x_b), y_oh)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_ce += loss.item()

        model.eval()
        val_ce = 0.0
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                y_oh = F.one_hot(y_b.long(), num_classes=args.class_size).float()
                val_ce += cross_entropy_with_onehot(model(x_b), y_oh).item()

        train_ce /= max(1, len(train_loader))
        val_ce   /= max(1, len(val_loader))
        train_history.append(train_ce)
        val_history.append(val_ce)
        print(f"  [seed {seed}] epoch {epoch:03d}  train_ce: {train_ce:.4f}  val_ce: {val_ce:.4f}")

        if val_ce < best_val:
            best_val = val_ce
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # load best checkpoint for prediction
    model.load_state_dict(best_state)
    if not args.no_save_model:
        ckpt = seed_checkpoint_path(seed)
        torch.save(best_state, ckpt)
        print(f"  [seed {seed}] best model (val_ce={best_val:.4f}) -> {ckpt}")

    prob_np = predict_probs(model, device, xs)
    return prob_np, train_history, val_history


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_cnn_vs_reference(
    xs: np.ndarray,
    mean_c: np.ndarray,
    var_c: np.ndarray,
    out_png: Path,
    out_pdf: Path,
) -> None:
    xg, p0, p1 = analytic_posterior_grid(MU0, SIG0, MU1, SIG1, RANGE_X_REF)
    xs_arr   = np.asarray(xs,     dtype=float)
    mean_c   = np.asarray(mean_c, dtype=float)
    yerr     = np.sqrt(np.clip(var_c, 0.0, None))

    fig, ax = plt.subplots(figsize=(9.5, 4.75))
    fig.patch.set_facecolor("#FAFBFC")
    ax.set_facecolor("#F8F9FA")
    ax.plot(xg, p0, color=LINE_CLASS_COLOR[0], lw=2.6, label="analytic P(y=0|x)")
    ax.plot(xg, p1, color=LINE_CLASS_COLOR[1], lw=2.6, label="analytic P(y=1|x)")
    ax.grid(axis="both", linestyle="--", linewidth=0.7, alpha=0.42)
    ax.set_axisbelow(True)

    for k in range(mean_c.shape[1]):
        pal = INFER_PALETTE[k % len(INFER_PALETTE)]
        ax.errorbar(
            xs_arr, mean_c[:, k], yerr=yerr[:, k],
            fmt="o", markersize=4.5,
            markerfacecolor=pal["marker_face"],
            markeredgecolor=pal["marker_edge"],
            markeredgewidth=1.1,
            ecolor=pal["err"], elinewidth=1.35,
            capsize=4.0, capthick=1.35,
            zorder=5,
            label=f"CNN c{k} mean ± σ (seeds)",
        )

    ax.set_xlabel("x")
    ax.set_ylabel("class probability")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def plot_training_loss(
    epochs_arr: np.ndarray,
    train_all: np.ndarray,
    val_all: np.ndarray,
    out_png: Path,
    out_pdf: Path,
) -> None:
    """train_all / val_all: (n_seeds, n_epochs)."""
    train_mean, train_std = train_all.mean(0), train_all.std(0)
    val_mean,   val_std   = val_all.mean(0),   val_all.std(0)

    fig, ax = plt.subplots(figsize=(8, 4.25))
    fig.patch.set_facecolor("#FAFBFC")
    ax.set_facecolor("#F8F9FA")

    ax.plot(epochs_arr, train_mean, color="#1976D2", lw=2.0, label="train CE (mean)")
    ax.fill_between(epochs_arr,
                    train_mean - train_std, train_mean + train_std,
                    color="#1976D2", alpha=0.2)

    ax.plot(epochs_arr, val_mean, color="#C62828", lw=2.0, label="val CE (mean)")
    ax.fill_between(epochs_arr,
                    val_mean - val_std, val_mean + val_std,
                    color="#C62828", alpha=0.2)

    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy (mean per epoch)")
    ax.grid(axis="both", linestyle="--", linewidth=0.7, alpha=0.42)
    ax.set_axisbelow(True)
    ax.legend(loc="best", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       type=Path,  default=DEFAULT_DATA)
    parser.add_argument("--epochs",     type=int,   default=1000)
    parser.add_argument("--batch-size", type=int,   default=2048 * 2)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--hidden",     type=int,   default=32)
    parser.add_argument("--dropout",    type=float, default=0.1)
    parser.add_argument("--val-frac",   type=float, default=0.1)
    parser.add_argument("--class-size", type=int,   default=2)
    parser.add_argument("--seeds",      type=int,   nargs="+", default=[0, 1, 2, 3, 4],
                        help="Model-init seeds (default: 0 1 2 3 4)")
    parser.add_argument("--data-split-seed", type=int, default=0,
                        help="Seed for train/val split, shared across all model seeds")
    parser.add_argument("--x",          type=str,   default=None)
    parser.add_argument("--x-file",     type=Path,  default=None)
    parser.add_argument("--no-plot",    action="store_true")
    parser.add_argument("--no-save-model", action="store_true")
    parser.add_argument("--retrain", action="store_true",
                        help="Force retraining even if per-seed checkpoints exist")
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"{args.data} not found.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # fixed data split shared by all seeds
    full_ds = GaussianMixtureNPYDataset(args.data)
    n_val   = max(1, int(len(full_ds) * args.val_frac))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.data_split_seed),
    )

    xs = load_x_array(args.x, args.x_file)
    if xs.size == 0:
        raise ValueError("No valid x values")
    print(f"Evaluating at {xs.size} x-points, seeds={args.seeds}")
    if args.retrain:
        print("Mode: retrain (--retrain)")
    else:
        missing = [s for s in args.seeds if not seed_checkpoint_path(s).is_file()]
        if missing:
            print(f"Mode: train (missing checkpoints for seeds {missing})")
        else:
            print("Mode: load checkpoints (use --retrain to force retraining)")

    all_probs:   list[np.ndarray] = []
    all_train_h: list[list[float]] = []
    all_val_h:   list[list[float]] = []

    for seed in args.seeds:
        print(f"\n── seed {seed} ──────────────────────────────────────────")
        ckpt = seed_checkpoint_path(seed)
        if not args.retrain and ckpt.is_file():
            prob_np = predict_from_checkpoint(seed, args, xs, device, ckpt)
            all_probs.append(prob_np)
        else:
            prob_np, train_h, val_h = train_one_seed(
                seed, args, train_ds, val_ds, xs, device
            )
            all_probs.append(prob_np)
            all_train_h.append(train_h)
            all_val_h.append(val_h)

    all_probs_arr = np.stack(all_probs, axis=0)          # (n_seeds, n_x, class_size)
    mean_c = all_probs_arr.mean(axis=0)                   # (n_x, class_size)
    var_c  = all_probs_arr.var(axis=0, ddof=0)            # (n_x, class_size)

    # ── print summary table ───────────────────────────────────────────────────
    header = ["x"] + [f"mean_c{k}" for k in range(args.class_size)] \
                   + [f"std_c{k}"  for k in range(args.class_size)]
    print("\n" + "\t".join(header))
    std_c = np.sqrt(var_c)
    for i in range(len(xs)):
        cells = ([f"{xs[i]:.6g}"]
                 + [f"{mean_c[i, k]:.6f}" for k in range(args.class_size)]
                 + [f"{std_c[i, k]:.6f}"  for k in range(args.class_size)])
        print("\t".join(cells))

    # ── save predictions ──────────────────────────────────────────────────────
    npz_path = FIG_DIR / "label_cnn_prediction_softmax.npz"
    np.savez(npz_path,
             xs=xs,
             prob_cnn=mean_c,    # backward-compat key used by plot_posterior.py
             mean_c=mean_c,
             var_c=var_c,
             all_probs=all_probs_arr)
    print(f"\nSaved predictions to {npz_path}")

    # ── save / plot loss history ──────────────────────────────────────────────
    loss_path = MODEL_DIR / "cnn1d_gaussian_loss_history.npz"
    if all_train_h:
        epochs_arr = np.arange(1, args.epochs + 1, dtype=np.int32)
        train_all = np.array(all_train_h, dtype=np.float64)
        val_all   = np.array(all_val_h,   dtype=np.float64)
        np.savez(loss_path, epoch=epochs_arr, train_ce=train_all, val_ce=val_all,
                 seeds=np.array(args.seeds))
        print(f"Saved loss history to {loss_path}")
        plot_training_loss(
            epochs_arr, train_all, val_all,
            FIG_DIR / "cnn1d_gaussian_training_loss.png",
            FIG_DIR / "cnn1d_gaussian_training_loss.pdf",
        )
    elif loss_path.is_file():
        loss_data = np.load(loss_path)
        print(f"Using existing loss history from {loss_path}")
        plot_training_loss(
            loss_data["epoch"], loss_data["train_ce"], loss_data["val_ce"],
            FIG_DIR / "cnn1d_gaussian_training_loss.png",
            FIG_DIR / "cnn1d_gaussian_training_loss.pdf",
        )
    else:
        print("Skipping loss plot (no training history and no saved loss file)")

    if not args.no_plot:
        plot_cnn_vs_reference(
            xs, mean_c, var_c,
            FIG_DIR / "label_cnn_prediction.png",
            FIG_DIR / "label_cnn_prediction.pdf",
        )


if __name__ == "__main__":
    main()
