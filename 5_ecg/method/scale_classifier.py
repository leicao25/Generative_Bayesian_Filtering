"""
Generative classification via maximum ELBO over candidate classes:

    ŷ = argmax_{c ∈ {N,S,V,F,Q}}  ELBO(x, c)

For each test beat x, the trained ECGCVAE encodes x under every class label c
and scores it as  -(MSE_recon + β·KLD)  using deterministic z = μ.
The class with the highest score wins.

Outputs
-------
  - Per-class precision / recall / F1
  - Accuracy / Brier / ECE / Coverage  (via utils.compute_and_print_metrics)
  - results/scale_confusion_matrix.png
  - results/scale_classification_result.txt
"""

import argparse
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scale_train import ECGCVAE, one_hot
from nn_train import MITBIHDataset, CLASS_NAMES, NUM_CLASSES
from utils import compute_and_print_metrics, add_gaussian_noise

DEFAULT_MODEL = os.path.join("models", "scale_l16_h256_bt1.0_lr1e3.pt")


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_path: str, latent_size: int,
               device: torch.device, dim_h: int = 256,
               dropout: float = 0.0) -> ECGCVAE:
    model = ECGCVAE(signal_len=280, latent_size=latent_size,
                    class_size=NUM_CLASSES, dim_h=dim_h,
                    dropout=dropout).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# ── ELBO scoring ──────────────────────────────────────────────────────────────

def elbo_scores(model: ECGCVAE, beats: torch.Tensor,
                beta: float = 1.0) -> torch.Tensor:
    """
    Compute per-sample ELBO score for every AAMI class.
    Uses deterministic z = μ (no reparameterisation at inference).

    beats  : [N, 1, 280]  — channel-first tensor from MITBIHDataset
    Returns: [N, NUM_CLASSES]  — higher = better fit to that class
    """
    N  = beats.size(0)
    C  = model.class_size
    L  = model.signal_len
    dev = beats.device

    x_flat = beats.squeeze(1)                                # [N, 280]
    # Tile each beat C times so we can score all classes in one forward pass
    x_rep  = x_flat.unsqueeze(1).expand(N, C, L).reshape(N * C, L)  # [N*C, 280]
    c_rep  = torch.eye(C, device=dev).repeat(N, 1)                   # [N*C, C]

    with torch.no_grad():
        mu, logvar = model.encode(x_rep, c_rep)
        recon      = model.decode(mu, c_rep)                 # deterministic z = μ

        recon_loss = F.mse_loss(recon, x_rep, reduction="none").sum(dim=1)  # [N*C]
        kld        = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
        elbo       = -(recon_loss + beta * kld)

    return elbo.view(N, C)                                   # [N, NUM_CLASSES]


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(
    model: ECGCVAE,
    loader: DataLoader,
    device: torch.device,
    noise_std: float = 0.0,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, Counter]:
    """Return (probs [N, C], labels [N], misclass_counter)."""
    all_probs:  list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    misclass_counter: Counter = Counter()
    running_total = running_correct = 0

    for batch_idx, (beats, labels) in enumerate(loader):
        beats = beats.to(device)
        if noise_std > 0.0:
            beats = add_gaussian_noise(beats, noise_std)

        scores = elbo_scores(model, beats, beta=beta)   # [B, C]
        probs  = F.softmax(scores, dim=1).cpu()
        preds  = probs.argmax(dim=1)

        all_probs.append(probs)
        all_labels.append(labels)
        for true, pred in zip(labels.tolist(), preds.tolist()):
            if true != pred:
                misclass_counter[(true, pred)] += 1

        running_total   += labels.size(0)
        running_correct += preds.eq(labels).sum().item()
        if (batch_idx + 1) % 5 == 0:
            print(f"  [{running_total:,}] running accuracy: "
                  f"{running_correct / running_total:.4f}")

    return (
        torch.cat(all_probs,  dim=0),
        torch.cat(all_labels, dim=0),
        misclass_counter,
    )


# ── Per-class F1 ──────────────────────────────────────────────────────────────

def print_per_class_f1(probs: torch.Tensor,
                       labels: torch.Tensor) -> tuple[dict, float, float]:
    preds = probs.argmax(dim=1).numpy()
    labs  = labels.numpy()
    n     = len(labs)

    per_class: dict[str, dict] = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = int(((preds == i) & (labs == i)).sum())
        fp = int(((preds == i) & (labs != i)).sum())
        fn = int(((preds != i) & (labs == i)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        per_class[name] = dict(precision=precision, recall=recall, f1=f1,
                               support=int((labs == i).sum()))

    macro_f1    = float(np.mean([v["f1"]      for v in per_class.values()]))
    weighted_f1 = float(sum(v["f1"] * v["support"] for v in per_class.values()) / n)

    print(f"\n{'Class':<6}{'Precision':>12}{'Recall':>10}{'F1':>10}{'Support':>12}")
    print("-" * 52)
    for name, v in per_class.items():
        print(f"  {name:<4}{v['precision']:>12.4f}{v['recall']:>10.4f}"
              f"{v['f1']:>10.4f}{v['support']:>12,}")
    print(f"\n  Macro    F1 : {macro_f1:.4f}")
    print(f"  Weighted F1 : {weighted_f1:.4f}")
    return per_class, macro_f1, weighted_f1


# ── Confusion matrix ──────────────────────────────────────────────────────────

def build_confusion_matrix(probs: torch.Tensor,
                           labels: torch.Tensor) -> np.ndarray:
    preds = probs.argmax(dim=1).numpy()
    labs  = labels.numpy()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(labs, preds):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm: np.ndarray, save_path: str) -> None:
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("ECGCVAE (max-ELBO)  |  Confusion Matrix — MIT-BIH AAMI (test split)",
                 fontsize=13, fontweight="bold")

    panels = [
        (cm,      ".0f", "Counts"),
        (cm_norm, ".2%", "Row-normalised  (Recall per class)"),
    ]
    for ax, (data, fmt, title) in zip(axes, panels):
        vmax = data.max() if data.max() > 0 else 1
        im = ax.imshow(data, interpolation="nearest", cmap="Oranges", vmin=0, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(CLASS_NAMES, fontsize=11)
        ax.set_yticklabels(CLASS_NAMES, fontsize=11)
        ax.set_xlabel("Predicted label", fontsize=11)
        ax.set_ylabel("True label",      fontsize=11)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        thresh = vmax / 2.0
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, format(data[i, j], fmt),
                        ha="center", va="center", fontsize=9,
                        color="white" if data[i, j] > thresh else "black")

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Confusion matrix saved → {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="ECGCVAE max-ELBO classifier on MIT-BIH test set"
    )
    parser.add_argument("--model",      type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--latent",     type=int,   default=16)
    parser.add_argument("--dim-h",      type=int,   default=256,
                        help="Must match scale_train.py --dim-h.")
    parser.add_argument("--dropout",    type=float, default=0.0,
                        help="Must match scale_train.py --dropout.")
    parser.add_argument("--data",       type=str,   default="dataset/mitbih_test.npz")
    parser.add_argument("--batch-size", type=int,   default=256)
    parser.add_argument("--noise-std",  type=float, default=0.4,
                        help="Std of Gaussian noise on z-score normalised beats (0=none).")
    parser.add_argument("--beta",       type=float, default=1.0,
                        help="KL weight in -(recon + beta·KLD); sweep 0~1 without retraining.")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    print(f"Model      : {args.model}")
    print(f"latent={args.latent}  dim_h={args.dim_h}  beta={args.beta}  noise_std={args.noise_std}")

    model       = load_model(args.model, args.latent, device, dim_h=args.dim_h, dropout=args.dropout)
    test_ds     = MITBIHDataset(args.data)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
    )
    print(f"Test beats : {len(test_ds):,}")

    probs, labels, misclass_counter = run_inference(
        model, test_loader, device,
        noise_std=args.noise_std, beta=args.beta,
    )

    # ── Standard metrics via utils ────────────────────────────────────────────
    print("\n── Standard metrics ─────────────────────────────────────────")
    m = compute_and_print_metrics(probs, labels, misclass_counter)

    # ── Per-class F1 ──────────────────────────────────────────────────────────
    print("\n── Per-class metrics ────────────────────────────────────────")
    _, macro_f1, weighted_f1 = print_per_class_f1(probs, labels)

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = build_confusion_matrix(probs, labels)
    plot_confusion_matrix(cm, os.path.join("results", "scale_confusion_matrix.png"))

    # ── Persist summary ───────────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    result_path = os.path.join("results", "scale_classification_result.txt")
    with open(result_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name}  beta={args.beta}  noise_std={args.noise_std:.3f}  "
            f"accuracy={m['accuracy']:.4f}  "
            f"macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}  "
            f"brier={m['brier']:.4f}  ece={m['ece']:.4f}  "
            f"coverage_75={m.get('coverage_75', float('nan')):.4f}\n"
        )
    print(f"\nResult appended → {result_path}")


if __name__ == "__main__":
    main()
