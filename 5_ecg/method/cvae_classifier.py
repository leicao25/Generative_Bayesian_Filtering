"""
CVAE Bayes classifier for MIT-BIH AAMI ECG beats.

Classification algorithm (gradient-based variational inference)
---------------------------------------------------------------
For each test beat x, n_sample parallel "particles" are optimised jointly:

  1. Initialise:
       pseudolabel_logits  ∈ ℝ^(bs*n_sample × class_size)   (learnable soft labels)
       z                   ∈ ℝ^(bs*n_sample × latent_size)   (initialised from encoder)

  2. Iterate n_steps of AdamW:
       c̃ = softmax(pseudolabel_logits)
       x̂ = decode(z, c̃)
       loss = MSE(x̂, x_rep) + z_prior_lambda * 0.5*‖z‖² * (1 + noise_std²)
       backward + step
       Add annealed Gaussian perturbations to logits and z

  3. Average softmax(pseudolabel_logits) over n_sample → class probabilities

Outputs
-------
  - Per-class precision / recall / F1
  - Accuracy / Brier / ECE / Coverage  (via utils.compute_and_print_metrics)
  - results/cvae_confusion_matrix.png
  - results/cvae_classification_result.txt

Usage
-----
    python cvae_classifier.py
    python cvae_classifier.py --n-sample 20 --n-steps 300
    python cvae_classifier.py --noise-std 0.1
"""

import argparse
import os
from collections import Counter

import numpy as np
import torch
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
plt.switch_backend("Agg")

from nn_train import MITBIHDataset, CLASS_NAMES, NUM_CLASSES
from cvae_train import CVAE, one_hot
from utils import add_gaussian_noise, compute_and_print_metrics

DEFAULT_MODEL = os.path.join("models", "cvae_best.pt")


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_path: str, latent_size: int,
               device: torch.device) -> CVAE:
    model = CVAE(signal_len=280, latent_size=latent_size,
                 class_size=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# ── Classification ────────────────────────────────────────────────────────────

def classification(
    model:          CVAE,
    test_loader:    DataLoader,
    device:         torch.device,
    n_sample:       int   = 30,
    n_steps:        int   = 60,
    lr:             float = 0.05,
    decay_base:     float = 0.98,
    z_prior_lambda: float = 0.9,
    noise_std:      float = 0.0,
    weight_decay:   float = 0.0,
    z_lr:           "float | None" = 0.01,
    logit_lr:       "float | None" = 0.25,
    z_init:         str   = "sample",
) -> tuple[torch.Tensor, torch.Tensor, Counter]:
    """
    Gradient-based variational inference.
    Returns (probs [N, C], labels [N], misclass_counter).

    z_init     : "sample" (encoder + reparameterisation), "mu" (encoder mean), "prior" (N(0,1))
    z_lr       : learning rate for z only (default: same as lr)
    logit_lr   : learning rate for pseudolabel_logits only (default: same as lr)
    weight_decay: AdamW weight_decay applied to both param groups
    """
    _z_lr     = z_lr     if z_lr     is not None else lr
    _logit_lr = logit_lr if logit_lr is not None else lr

    model.eval()
    all_probs:  list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    misclass_counter: Counter = Counter()

    for batch_idx, (beats, labels) in enumerate(test_loader):
        beats, labels = beats.to(device), labels.to(device)
        if noise_std > 0.0:
            beats = add_gaussian_noise(beats, noise_std)
        bs = beats.size(0)

        # Tile each beat n_sample times
        repeated_beats = beats.repeat_interleave(n_sample, dim=0)  # (bs*n_sample,1,280)

        # Initialise pseudolabel logits and z
        pseudolabel_logits = torch.zeros(
            bs * n_sample, model.class_size, device=device, requires_grad=True,
        )
        with torch.no_grad():
            init_c         = F.softmax(pseudolabel_logits, dim=1)
            mu_z, logvar_z = model.encode(repeated_beats, init_c)
            if z_init == "mu":
                z_start = mu_z
            elif z_init == "prior":
                z_start = torch.randn_like(mu_z)
            else:  # "sample"
                z_start = mu_z + torch.exp(0.5 * logvar_z) * torch.randn_like(mu_z)
        z = z_start.detach().requires_grad_(True)

        opt = optim.AdamW(
            [{"params": [pseudolabel_logits], "lr": _logit_lr},
             {"params": [z],                  "lr": _z_lr}],
            weight_decay=weight_decay,
        )

        for step in range(n_steps):
            opt.zero_grad()
            c̃       = F.softmax(pseudolabel_logits, dim=1)
            recon    = model.decode(z, c̃)
            mse      = F.mse_loss(recon, repeated_beats, reduction="mean")
            z_reg    = 0.5 * (z ** 2).mean()
            loss     = mse + z_prior_lambda * z_reg * (1 + noise_std ** 2)
            loss.backward()
            opt.step()

            # Annealed stochastic perturbation (each param scales with its own lr)
            with torch.no_grad():
                logit_std = (_logit_lr * (decay_base ** step)) ** 0.5
                z_std     = (_z_lr     * (decay_base ** step)) ** 0.5
                pseudolabel_logits.add_(logit_std * torch.randn_like(pseudolabel_logits))
                z.add_(z_std * torch.randn_like(z))

        with torch.no_grad():
            c̃    = F.softmax(pseudolabel_logits, dim=1)       # (bs*n_sample, C)
            probs = c̃.view(bs, n_sample, model.class_size).mean(dim=1)  # (bs, C)

        preds = probs.argmax(dim=1)
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

        for true, pred in zip(labels.cpu().numpy(), preds.cpu().numpy()):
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
    fig.suptitle("CVAE  |  Confusion Matrix — MIT-BIH AAMI (test split)",
                 fontsize=13, fontweight="bold")

    panels = [
        (cm,      ".0f", "Counts"),
        (cm_norm, ".2%", "Row-normalised  (Recall per class)"),
    ]
    for ax, (data, fmt, title) in zip(axes, panels):
        vmax = data.max() if data.max() > 0 else 1
        im = ax.imshow(data, interpolation="nearest", cmap="BuGn", vmin=0, vmax=vmax)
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
        description="CVAE gradient-based Bayes classifier — MIT-BIH AAMI"
    )
    parser.add_argument("--model",          type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--latent",         type=int,   default=32,
                        help="Must match training (--latent in cvae_train.py).")
    parser.add_argument("--data",           type=str,   default="dataset/mitbih_test.npz")
    parser.add_argument("--batch-size",     type=int,   default=128,
                        help="Smaller batches recommended: n_steps optimisations per batch.")
    parser.add_argument("--n-sample",       type=int,   default=30,
                        help="Parallel particles per test beat.")
    parser.add_argument("--n-steps",        type=int,   default=60,
                        help="Gradient-descent steps per batch.")
    parser.add_argument("--lr",             type=float, default=0.05)
    parser.add_argument("--decay-base",     type=float, default=0.98,
                        help="Per-step multiplier on perturbation scale: lr * decay_base^step.")
    parser.add_argument("--z-prior-lambda", type=float, default=0.9)
    parser.add_argument("--noise-std",      type=float, default=0.4,
                        help="Gaussian noise std on z-score normalised beats (0=none).")
    parser.add_argument("--weight-decay",   type=float, default=0.0,
                        help="AdamW weight_decay for z and logit optimisation.")
    parser.add_argument("--z-lr",           type=float, default=0.01,
                        help="Learning rate for z only (0=freeze z at encoder output).")
    parser.add_argument("--logit-lr",       type=float, default=0.25,
                        help="Learning rate for pseudolabel_logits.")
    parser.add_argument("--z-init",         type=str,   default="sample",
                        choices=["sample", "mu", "prior"],
                        help="z initialisation: sample=encoder+reparam, mu=encoder mean, prior=N(0,1).")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device         : {device}")
    print(f"Model          : {args.model}")
    _zlr = args.z_lr    if args.z_lr    is not None else args.lr
    _llr = args.logit_lr if args.logit_lr is not None else args.lr
    print(f"n_sample={args.n_sample}  n_steps={args.n_steps}  lr={args.lr}  "
          f"z_lr={_zlr}  logit_lr={_llr}  "
          f"weight_decay={args.weight_decay}  z_init={args.z_init}  "
          f"noise_std={args.noise_std}")

    model = load_model(args.model, args.latent, device)

    test_loader = DataLoader(
        MITBIHDataset(args.data),
        batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )
    print(f"Test beats     : {len(test_loader.dataset):,}")

    all_probs, all_labels, misclass_counter = classification(
        model, test_loader, device,
        n_sample=args.n_sample,
        n_steps=args.n_steps,
        lr=args.lr,
        decay_base=args.decay_base,
        z_prior_lambda=args.z_prior_lambda,
        noise_std=args.noise_std,
        weight_decay=args.weight_decay,
        z_lr=args.z_lr,
        logit_lr=args.logit_lr,
        z_init=args.z_init,
    )

    print("\n── Standard metrics ─────────────────────────────────────────")
    m = compute_and_print_metrics(all_probs, all_labels, misclass_counter)

    print("\n── Per-class metrics ────────────────────────────────────────")
    _, macro_f1, weighted_f1 = print_per_class_f1(all_probs, all_labels)

    plot_confusion_matrix(
        all_probs, all_labels,
        os.path.join("results", "cvae_confusion_matrix.png"),
    )

    os.makedirs("results", exist_ok=True)
    result_path = os.path.join("results", "cvae_classification_result.txt")
    with open(result_path, "a") as f:
        model_name = os.path.basename(args.model)
        _zlr = args.z_lr if args.z_lr is not None else args.lr
        _llr = args.logit_lr if args.logit_lr is not None else args.lr
        f.write(
            f"model={model_name}  n_sample={args.n_sample}  n_steps={args.n_steps}  "
            f"noise_std={args.noise_std:.3f}  z_init={args.z_init}  "
            f"z_lr={_zlr}  logit_lr={_llr}  wd={args.weight_decay}  "
            f"accuracy={m['accuracy']:.4f}  "
            f"macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}  "
            f"brier={m['brier']:.4f}  ece={m['ece']:.4f}  "
            f"coverage_75={m.get('coverage_75', float('nan')):.4f}\n"
        )
    print(f"\nResult appended → {result_path}")


if __name__ == "__main__":
    main()
