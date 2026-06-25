"""
Generative Bayesian Filter (GBF) for MIT-BIH AAMI ECG beat sequences.

Combines the CVAE observation model (cvae_train.py) with a Bayesian filter
that propagates beliefs beat-by-beat within each patient record.

Algorithm (per beat t, across all active records in parallel)
-------------------------------------------------------------
  1. Predict  : c_prior = normalise( c_{t-1} @ A )
                (A is the empirical transition matrix from the training NPZ)

  2. Update   : gradient descent on [pseudolabel_logits, z] for n_steps steps
                Initialise  pseudolabel_logits = log(c_prior)  (warm-start from prior)
                            z ~ q(z | x, c_prior)
                Minimise:   MSE(decode(z, softmax(logits)), x)
                          + z_prior_lambda * 0.5*||z||²  * (1 + noise_std²)
                          + prior_lambda   * H(c_prior, softmax(logits)) * (1 + noise_std²)
                Perturb both tensors with annealed Gaussian noise each step.

  3. Posterior: c_t = mean over n_sample particles of softmax(pseudolabel_logits)

All test records are processed in parallel at each shared timestep t.
Records shorter than max_len simply stop contributing after their last beat.

Outputs
-------
  - Per-class precision / recall / F1
  - Accuracy / Brier / ECE / Coverage  (via utils.compute_and_print_metrics)
  - results/gbf_confusion_matrix.png
  - results/gbf_classification_result.txt

Usage
-----
    python gbf_classifier.py
    python gbf_classifier.py --noise-std 0.1
    python gbf_classifier.py --n-steps 100 --n-sample 8
"""

import argparse
import os
from collections import Counter

import numpy as np
import torch
from torch import optim
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nn_train import CLASS_NAMES, NUM_CLASSES
from cvae_train import CVAE
from utils import add_gaussian_noise, compute_and_print_metrics

DEFAULT_MODEL = os.path.join("models", "cvae_best.pt")
DEFAULT_TEST  = "dataset/mitbih_test.npz"
DEFAULT_TRAIN = "dataset/mitbih_train.npz"


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_path: str, latent_size: int,
               device: torch.device) -> CVAE:
    model = CVAE(signal_len=280, latent_size=latent_size,
                 class_size=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# ── Data loading ──────────────────────────────────────────────────────────────

def load_sequences(npz_path: str) -> tuple[list, list, list]:
    """
    Load per-record beat sequences from an NPZ file.

    Returns
    -------
    beat_seqs  : list of (N_r, 1, 280) float32 numpy arrays  (z-score normalised)
    label_seqs : list of (N_r,) int64 numpy arrays
    records    : list of int record IDs
    """
    d       = np.load(npz_path, allow_pickle=True)
    records = [int(r) for r in d["records"]]
    beat_seqs:  list[np.ndarray] = []
    label_seqs: list[np.ndarray] = []

    for rec in records:
        beats  = d[f"beats_{rec}"].astype(np.float32)   # (N_r, 280)
        labels = d[f"labels_{rec}"].astype(np.int64)    # (N_r,)
        # Per-beat z-score  (must match MITBIHDataset / nn_train.py)
        mu  = beats.mean(axis=1, keepdims=True)
        sig = beats.std( axis=1, keepdims=True) + 1e-8
        beats = (beats - mu) / sig
        beat_seqs.append(beats[:, None, :])              # (N_r, 1, 280)
        label_seqs.append(labels)

    return beat_seqs, label_seqs, records


# ── Transition matrix ─────────────────────────────────────────────────────────

def load_transition_matrix(train_npz: str) -> np.ndarray:
    """Return (NUM_CLASSES, NUM_CLASSES) empirical matrix from training NPZ."""
    return np.load(train_npz, allow_pickle=True)["T"].astype(np.float64)


# ── Bayesian prediction step ──────────────────────────────────────────────────

def bayesian_predict(A: torch.Tensor, c_prev: torch.Tensor) -> torch.Tensor:
    """
    Propagate belief through transition matrix.

    A      : (C, C)   row-stochastic
    c_prev : (K, C)   current belief for K records
    Returns  (K, C)   normalised prior
    """
    c_prior = c_prev @ A                              # (K, C)
    c_prior = c_prior.clamp_min(0)
    return c_prior / c_prior.sum(dim=1, keepdim=True).clamp_min(1e-12)


# ── CVAE observation update ───────────────────────────────────────────────────

def cvae_update(
    model:          CVAE,
    obs:            torch.Tensor,
    c_prior:        torch.Tensor,
    n_sample:       int   = 10,
    n_steps:        int   = 150,
    lr:             float = 0.03,
    decay_base:     float = 0.95,
    z_prior_lambda: float = 0.9,
    prior_lambda:   float = 0.01,
    noise_std:      float = 0.0,
    device:         torch.device = torch.device("cpu"),
    z_lr:           "float | None" = None,
    logit_lr:       "float | None" = None,
) -> torch.Tensor:
    """
    Update belief given observation using CVAE.

    obs     : (K, 1, 280)   current beat (may already include Gaussian noise)
    c_prior : (K, C)        prior belief from transition  (detached)
    Returns   (K, C)        posterior belief
    """
    K = obs.size(0)
    C = model.class_size

    # Tile: K records × n_sample particles each
    repeated_obs   = obs.repeat_interleave(n_sample, dim=0)       # (K*n_sample, 1, 280)
    repeated_prior = c_prior.repeat_interleave(n_sample, dim=0).detach()  # (K*n_sample, C)

    # Warm-start pseudolabel logits from the prior
    log_prior          = torch.log(repeated_prior.clamp_min(1e-8))
    pseudolabel_logits = log_prior.detach().clone().requires_grad_(True)

    # Warm-start z from the encoder (using prior as soft condition)
    with torch.no_grad():
        init_c         = F.softmax(pseudolabel_logits, dim=1)
        mu_z, logvar_z = model.encode(repeated_obs, init_c)
        z_init         = mu_z + torch.exp(0.5 * logvar_z) * torch.randn_like(mu_z)
    z = z_init.detach().requires_grad_(True)

    _z_lr     = z_lr     if z_lr     is not None else lr
    _logit_lr = logit_lr if logit_lr is not None else lr
    opt = optim.AdamW(
        [{"params": [pseudolabel_logits], "lr": _logit_lr},
         {"params": [z],                  "lr": _z_lr}],
    )

    noise_scale = 1.0 + noise_std ** 2   # heavier regularisation under noise

    for step in range(n_steps):
        opt.zero_grad()
        q          = F.softmax(pseudolabel_logits, dim=1)
        recon      = model.decode(z, q)

        mse        = F.mse_loss(recon, repeated_obs, reduction="mean")
        z_reg      = 0.5 * (z ** 2).mean()
        prior_loss = -(repeated_prior * F.log_softmax(pseudolabel_logits, dim=1)).sum(dim=1).mean()

        loss = (mse
                + z_prior_lambda * noise_scale * z_reg
                + prior_lambda   * noise_scale * prior_loss)
        loss.backward()
        opt.step()

        # Annealed stochastic perturbation (each param scales with its own lr)
        with torch.no_grad():
            logit_std = (_logit_lr * (decay_base ** step)) ** 0.5
            z_std     = (_z_lr     * (decay_base ** step)) ** 0.5
            pseudolabel_logits.add_(logit_std * torch.randn_like(pseudolabel_logits))
            z.add_(z_std * torch.randn_like(z))

    with torch.no_grad():
        q         = F.softmax(pseudolabel_logits, dim=1)         # (K*n_sample, C)
        posterior = q.view(K, n_sample, C).mean(dim=1)           # (K, C)

    return posterior


# ── GBF over all test records ─────────────────────────────────────────────────

def run_gbf(
    model:          CVAE,
    beat_seqs:      list[np.ndarray],
    label_seqs:     list[np.ndarray],
    records:        list[int],
    A:              torch.Tensor,
    device:         torch.device,
    n_sample:       int   = 10,
    n_steps:        int   = 150,
    lr:             float = 0.03,
    decay_base:     float = 0.95,
    z_prior_lambda: float = 0.9,
    prior_lambda:   float = 0.01,
    noise_std:      float = 0.0,
    z_lr:           "float | None" = None,
    logit_lr:       "float | None" = None,
) -> tuple[torch.Tensor, torch.Tensor, Counter]:
    """
    Run GBF on all test records in parallel (batched by timestep).

    Returns (all_probs [N_total, C], all_labels [N_total], misclass_counter).
    """
    R       = len(beat_seqs)
    C       = model.class_size
    max_len = max(len(s) for s in beat_seqs)

    # Per-record belief states  (1, C) each
    beliefs = [torch.full((1, C), 1.0 / C, device=device) for _ in range(R)]

    all_probs_list:  list[torch.Tensor] = []
    all_labels_list: list[torch.Tensor] = []
    misclass_counter: Counter = Counter()

    for t in range(max_len):
        # Records still active at this timestep
        active = [r for r in range(R) if t < len(beat_seqs[r])]
        if not active:
            break

        # ── Build observation batch  (K, 1, 280) ─────────────────────────────
        obs_batch = torch.from_numpy(
            np.stack([beat_seqs[r][t] for r in active], axis=0)
        ).to(device)                                               # (K, 1, 280)

        if noise_std > 0.0:
            obs_batch = add_gaussian_noise(obs_batch, noise_std)

        # ── Bayesian predict  (K, C) ──────────────────────────────────────────
        c_prior_batch = bayesian_predict(
            A,
            torch.cat([beliefs[r] for r in active], dim=0),       # (K, C)
        )

        # ── CVAE update  (K, C) ───────────────────────────────────────────────
        c_new = cvae_update(
            model, obs_batch, c_prior_batch,
            n_sample=n_sample, n_steps=n_steps,
            lr=lr, decay_base=decay_base,
            z_prior_lambda=z_prior_lambda,
            prior_lambda=prior_lambda,
            noise_std=noise_std, device=device,
            z_lr=z_lr, logit_lr=logit_lr,
        )

        # ── Update beliefs and record results ─────────────────────────────────
        truth_batch = torch.tensor([label_seqs[r][t] for r in active], dtype=torch.long)
        all_probs_list.append(c_new.cpu())
        all_labels_list.append(truth_batch)

        for i, r in enumerate(active):
            beliefs[r] = c_new[i : i + 1].detach()
            true_lbl   = int(label_seqs[r][t])
            pred_lbl   = int(c_new[i].argmax().item())
            if true_lbl != pred_lbl:
                misclass_counter[(true_lbl, pred_lbl)] += 1

        # ── Progress ──────────────────────────────────────────────────────────
        if (t + 1) % 200 == 0:
            sofar_probs  = torch.cat(all_probs_list,  dim=0)
            sofar_labels = torch.cat(all_labels_list, dim=0)
            acc = (sofar_probs.argmax(dim=1) == sofar_labels).float().mean().item()
            print(f"  t={t+1:5d}/{max_len}  |  {len(active):2d} active records  "
                  f"|  running accuracy: {acc:.4f}")

    all_probs  = torch.cat(all_probs_list,  dim=0)   # (N_total, C)
    all_labels = torch.cat(all_labels_list, dim=0)   # (N_total,)
    return all_probs, all_labels, misclass_counter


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
    fig.suptitle("GBF (CVAE + Bayesian Filter)  |  Confusion Matrix — MIT-BIH AAMI (test split)",
                 fontsize=13, fontweight="bold")

    panels = [
        (cm,      ".0f", "Counts"),
        (cm_norm, ".2%", "Row-normalised  (Recall per class)"),
    ]
    for ax, (data, fmt, title) in zip(axes, panels):
        vmax = data.max() if data.max() > 0 else 1
        im = ax.imshow(data, interpolation="nearest", cmap="YlOrBr", vmin=0, vmax=vmax)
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
        description="Generative Bayesian Filter — CVAE + transition matrix  (MIT-BIH AAMI)"
    )
    parser.add_argument("--model",          type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--latent",         type=int,   default=32,
                        help="Latent size (must match cvae_train.py --latent).")
    parser.add_argument("--data",           type=str,   default=DEFAULT_TEST)
    parser.add_argument("--train-data",     type=str,   default=DEFAULT_TRAIN)
    parser.add_argument("--n-sample",       type=int,   default=10,
                        help="Particles per observation (higher = more accurate, slower).")
    parser.add_argument("--n-steps",        type=int,   default=150,
                        help="Gradient-descent steps per timestep.")
    parser.add_argument("--lr",             type=float, default=0.03)
    parser.add_argument("--decay-base",     type=float, default=0.95,
                        help="Per-step multiplier on perturbation scale: lr * decay_base^step.")
    parser.add_argument("--z-prior-lambda", type=float, default=0.9,
                        help="Weight on z L2 regularisation.")
    parser.add_argument("--prior-lambda",   type=float, default=0.01,
                        help="Weight on soft cross-entropy toward the transition prior.")
    parser.add_argument("--noise-std",      type=float, default=0.4,
                        help="Gaussian noise std on z-score normalised beats (0=none).")
    parser.add_argument("--z-lr",           type=float, default=None,
                        help="Learning rate for z only (default: same as --lr).")
    parser.add_argument("--logit-lr",       type=float, default=None,
                        help="Learning rate for pseudolabel_logits only (default: same as --lr).")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device         : {device}")
    print(f"Model          : {args.model}")
    print(f"n_sample={args.n_sample}  n_steps={args.n_steps}  "
          f"prior_lambda={args.prior_lambda}  noise_std={args.noise_std}")

    model = load_model(args.model, args.latent, device)

    # ── Load test sequences ───────────────────────────────────────────────────
    print(f"\nLoading test sequences from {args.data} ...")
    beat_seqs, label_seqs, records = load_sequences(args.data)
    total_beats = sum(len(s) for s in beat_seqs)
    print(f"Test records   : {records}")
    for r, rec in enumerate(records):
        print(f"  Record {rec:3d} : {len(beat_seqs[r]):,} beats")
    print(f"Total beats    : {total_beats:,}")

    # ── Load transition matrix from training NPZ ──────────────────────────────
    print(f"\nLoading transition matrix from {args.train_data} ...")
    A_np = load_transition_matrix(args.train_data)
    print(f"A:\n{np.round(A_np, 4)}")
    A = torch.from_numpy(A_np).float().to(device)

    # ── Run GBF ───────────────────────────────────────────────────────────────
    print("\nRunning GBF ...")
    all_probs, all_labels, misclass_counter = run_gbf(
        model, beat_seqs, label_seqs, records, A, device,
        n_sample=args.n_sample,
        n_steps=args.n_steps,
        lr=args.lr,
        decay_base=args.decay_base,
        z_prior_lambda=args.z_prior_lambda,
        prior_lambda=args.prior_lambda,
        noise_std=args.noise_std,
        z_lr=args.z_lr,
        logit_lr=args.logit_lr,
    )

    # ── Metrics ───────────────────────────────────────────────────────────────
    print("\n── Standard metrics ─────────────────────────────────────────")
    m = compute_and_print_metrics(all_probs, all_labels, misclass_counter)

    print("\n── Per-class metrics ────────────────────────────────────────")
    _, macro_f1, weighted_f1 = print_per_class_f1(all_probs, all_labels)

    os.makedirs("results", exist_ok=True)
    plot_confusion_matrix(
        all_probs, all_labels,
        os.path.join("results", "gbf_confusion_matrix.png"),
    )

    result_path = os.path.join("results", "gbf_classification_result.txt")
    with open(result_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name}  n_sample={args.n_sample}  n_steps={args.n_steps}  "
            f"noise_std={args.noise_std:.3f}  prior_lambda={args.prior_lambda}  "
            f"accuracy={m['accuracy']:.4f}  "
            f"macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}  "
            f"brier={m['brier']:.4f}  ece={m['ece']:.4f}  "
            f"coverage_75={m.get('coverage_75', float('nan')):.4f}\n"
        )
    print(f"\nResult appended → {result_path}")


if __name__ == "__main__":
    main()
