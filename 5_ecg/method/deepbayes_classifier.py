"""
DeepBayes GBZ (model F) — IS-ELBO Bayes classifier on MIT-BIH AAMI test set.

Classification rule:
  For each class c ∈ {N, S, V, F, Q}:
    ELBO_c(x) = E_{z~q(z|x,y_c)}[ log p(x|z) + log p(y_c|z) - log q(z|x,y_c) + log p(z) ]
              ≈ logsumexp_k(w_k) - log K           (K importance samples)
  Predict: ŷ = argmax_c  ELBO_c(x)

Outputs
-------
  - Per-class precision / recall / F1
  - Accuracy / Brier / ECE / Coverage  (via utils.compute_and_print_metrics)
  - results/deepbayes_confusion_matrix.png
  - results/deepbayes_classification_result.txt

Usage
-----
    python deepbayes_classifier.py
    python deepbayes_classifier.py --K 20 --noise-std 0.1
    python deepbayes_classifier.py --model models/deepbayes_epoch300.pt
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

from nn_train import MITBIHDataset, CLASS_NAMES, NUM_CLASSES
from deepbayes_train import GBZ
from utils import add_gaussian_noise, compute_and_print_metrics

DEFAULT_MODEL = os.path.join("models", "deepbayes_epoch500.pt")


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_path: str, latent_size: int,
               dim_h: int, device: torch.device) -> GBZ:
    model = GBZ(class_size=NUM_CLASSES, latent_size=latent_size,
                dim_h=dim_h).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# ── IS-ELBO scoring ───────────────────────────────────────────────────────────

def elbo_per_class(
    model:  GBZ,
    x:      torch.Tensor,
    c_idx:  int,
    K:      int,
    device: torch.device,
) -> torch.Tensor:
    """
    Importance-sampling estimate of log p(x, y=c) up to a constant.

    x     : (N, 1, 280)
    K     : number of importance samples per input
    Returns (N,) tensor of log-IS-estimates
    """
    N = x.size(0)
    c = torch.zeros(N, model.class_size, device=device)
    c[:, c_idx] = 1.0

    x_rep = x.repeat_interleave(K, dim=0)    # (N*K, 1, 280)
    c_rep = c.repeat_interleave(K, dim=0)    # (N*K, class_size)

    with torch.no_grad():
        mu, logvar = model.encode(x_rep, c_rep)
        std = torch.exp(0.5 * logvar)
        z   = mu + std * torch.randn_like(std)

        recon_x = model.decode(z)                                      # (N*K, 1, 280)
        logp_x  = -F.mse_loss(
            recon_x.view(N * K, -1),
            x_rep.view(N * K, -1),
            reduction="none",
        ).sum(dim=1)                                                    # (N*K,)

        logit_y = model.pyz(z)
        logp_y  = F.log_softmax(logit_y, dim=1)[:, c_idx]             # (N*K,)

        log_pz  = -0.5 * z.pow(2).sum(dim=1)
        log_qz  = -0.5 * (((z - mu) / std).pow(2) + logvar).sum(dim=1)

        elbo_k = (logp_x + logp_y + log_pz - log_qz).view(N, K)      # (N, K)
        elbo   = torch.logsumexp(elbo_k, dim=1) - torch.log(
            torch.tensor(float(K), device=device)
        )

    return elbo                                                         # (N,)


# ── Inference ─────────────────────────────────────────────────────────────────

def classification(
    model:      GBZ,
    test_loader: DataLoader,
    device:     torch.device,
    K:          int   = 10,
    noise_std:  float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, Counter]:
    model.eval()
    all_probs:  list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    misclass_counter: Counter = Counter()

    for batch_idx, (beats, labels) in enumerate(test_loader):
        x = beats.to(device)
        if noise_std > 0.0:
            x = add_gaussian_noise(x, noise_std)

        # Score each class  →  (B, class_size)
        elbos = torch.stack(
            [elbo_per_class(model, x, c, K, device)
             for c in range(model.class_size)],
            dim=1,
        )
        probs = F.softmax(elbos, dim=1).cpu()
        preds = probs.argmax(dim=1)

        all_probs.append(probs)
        all_labels.append(labels)
        for true, pred in zip(labels.numpy(), preds.numpy()):
            if true != pred:
                misclass_counter[(int(true), int(pred))] += 1

        if (batch_idx + 1) % 5 == 0:
            total   = sum(l.size(0) for l in all_labels)
            correct = sum(p.argmax(dim=1).eq(l).sum().item()
                          for p, l in zip(all_probs, all_labels))
            print(f"  [{total:,}] running accuracy: {correct / total:.4f}")

    return (
        torch.cat(all_probs,  dim=0),
        torch.cat(all_labels, dim=0),
        misclass_counter,
    )


# ── Per-class F1 ──────────────────────────────────────────────────────────────

def print_per_class_f1(
    probs:  torch.Tensor,
    labels: torch.Tensor,
) -> tuple[dict, float, float]:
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

    macro_f1    = float(np.mean([v["f1"] for v in per_class.values()]))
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

def plot_confusion_matrix(
    probs:     torch.Tensor,
    labels:    torch.Tensor,
    save_path: str,
) -> None:
    preds = probs.argmax(dim=1).numpy()
    labs  = labels.numpy()
    cm    = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(labs, preds):
        cm[t, p] += 1
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("DeepBayes GBZ  |  Confusion Matrix — MIT-BIH AAMI (test split)",
                 fontsize=13, fontweight="bold")

    panels = [
        (cm,      ".0f", "Counts"),
        (cm_norm, ".2%", "Row-normalised  (Recall per class)"),
    ]
    for ax, (data, fmt, title) in zip(axes, panels):
        vmax = data.max() if data.max() > 0 else 1
        im = ax.imshow(data, interpolation="nearest", cmap="Reds", vmin=0, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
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
        description="DeepBayes GBZ IS-ELBO classifier — MIT-BIH AAMI"
    )
    parser.add_argument("--model",      type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--latent",     type=int,   default=64)
    parser.add_argument("--dim-h",      type=int,   default=256)
    parser.add_argument("--data",       type=str,   default="dataset/mitbih_test.npz")
    parser.add_argument("--batch-size", type=int,   default=256)
    parser.add_argument("--K",          type=int,   default=10,
                        help="Number of importance samples per class (higher = more accurate).")
    parser.add_argument("--noise-std",  type=float, default=0.0,
                        help="Gaussian noise std on z-score normalised beats (0=none).")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device      : {device}")
    print(f"Model       : {args.model}")
    print(f"K={args.K}  noise_std={args.noise_std}")

    model = load_model(args.model, args.latent, args.dim_h, device)

    test_loader = DataLoader(
        MITBIHDataset(args.data),
        batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )
    print(f"Test beats  : {len(test_loader.dataset):,}")

    all_probs, all_labels, misclass_counter = classification(
        model, test_loader, device, K=args.K, noise_std=args.noise_std,
    )

    print("\n── Standard metrics ─────────────────────────────────────────")
    m = compute_and_print_metrics(all_probs, all_labels, misclass_counter)

    print("\n── Per-class metrics ────────────────────────────────────────")
    _, macro_f1, weighted_f1 = print_per_class_f1(all_probs, all_labels)

    plot_confusion_matrix(
        all_probs, all_labels,
        os.path.join("results", "deepbayes_confusion_matrix.png"),
    )

    os.makedirs("results", exist_ok=True)
    result_path = os.path.join("results", "deepbayes_classification_result.txt")
    with open(result_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name}  K={args.K}  noise_std={args.noise_std:.3f}  "
            f"accuracy={m['accuracy']:.4f}  "
            f"macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}  "
            f"brier={m['brier']:.4f}  ece={m['ece']:.4f}  "
            f"coverage_75={m.get('coverage_75', float('nan')):.4f}\n"
        )
    print(f"\nResult appended → {result_path}")


if __name__ == "__main__":
    main()
