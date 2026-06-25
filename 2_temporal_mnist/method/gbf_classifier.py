"""
Generative Bayesian Filter (GBF) classifier.

Combines CVAE-based observation likelihood (from cvae_classifier.py) with
a Bayesian filter that propagates beliefs through the transition matrix A.

At each timestep t for each sequence:
  1. Predict prior:   c_prior = normalize(A^T @ c_{t-1})
  2. CVAE update:     optimize pseudolabels initialized from c_prior,
                      with prior regularization loss (soft cross-entropy)
  3. Posterior:       c_t = mean softmax over n_sample particles

Reference: bayesian_mnist.py (bayesian_cvae_filter)

Usage:
    python gbf_classifier.py
    python gbf_classifier.py --flip-ratio 0.1
"""

import argparse
import os
from collections import Counter

import torch
from torch import optim
from torch.nn import functional as F

from cvae_train import CVAE
from utils import add_pixel_flip_noise, compute_and_print_metrics, estimate_transition_matrix

DEFAULT_MODEL = os.path.join("models", "cvae_best.pt")
DEFAULT_DATA  = "data/temporal_mnist_test.pt"


# ---------------------------------------------------------------------------
# Data loading (preserves sequence structure)
# ---------------------------------------------------------------------------

def load_sequences(data_path, device="cpu"):
    """
    Returns:
        images: (N, T, 1, H, W)  float32
        labels: (N, T)            long
    """
    data   = torch.load(data_path, map_location=device)
    images = data["images"].float()              # (N, T, H, W)
    labels = data["labels"].long()               # (N, T)
    N, T, H, W = images.shape
    images = images.view(N, T, 1, H, W)          # add channel dim
    return images, labels


# ---------------------------------------------------------------------------
# Bayesian prediction step
# ---------------------------------------------------------------------------

def bayesian_predict(A, c_prev):
    """
    Apply transition matrix: c_prior = normalize(A^T @ c_prev)

    A:      (class_size, class_size)
    c_prev: (N, class_size)
    Returns (N, class_size)
    """
    c_prior = c_prev @ A                          # (N, class_size)  A^T @ c = c @ A for row vectors
    c_prior = c_prior.clamp_min(0)
    c_prior = c_prior / c_prior.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return c_prior


# ---------------------------------------------------------------------------
# CVAE observation update (with prior regularization)
# ---------------------------------------------------------------------------

def cvae_update(
    model, obs, c_prior,
    n_sample=10, n_steps=150,
    lr=0.03, decay_base=0.95, z_prior_lambda=0.25, prior_lambda=0.001,
    flip_ratio=0.0,
    device="cuda",
):
    """
    Update belief given observation using CVAE.

    obs:     (N, 1, 28, 28)  (may already include pixel-flip noise)
    c_prior: (N, class_size)  prior belief from transition
    Returns: (N, class_size)  posterior belief
    """
    N  = obs.size(0)
    C  = model.class_size

    # tile obs: (N*n_sample, 1, 28, 28)
    repeated_obs   = obs.repeat_interleave(n_sample, dim=0)
    # tile prior: (N*n_sample, class_size)
    repeated_prior = c_prior.repeat_interleave(n_sample, dim=0).detach()

    # Initialize pseudolabel logits from the Bayesian prior belief
    log_prior = torch.log(repeated_prior.clamp_min(1e-8))
    pseudolabel_logits = log_prior.detach().clone().requires_grad_(True)

    with torch.no_grad():
        init_c = F.softmax(pseudolabel_logits, dim=1)
        mu_z, logvar_z = model.encode(repeated_obs, init_c)
        z_init = mu_z + torch.exp(0.5 * logvar_z) * torch.randn_like(mu_z)
    z = z_init.detach().requires_grad_(True)

    opt = optim.AdamW([pseudolabel_logits, z], lr=lr)

    for step in range(n_steps):
        opt.zero_grad()
        q = F.softmax(pseudolabel_logits, dim=1)
        recon = model.decode(z, q)

        mse        = F.mse_loss(recon, repeated_obs, reduction='mean')
        z_reg      = 0.5 * (z ** 2).mean()
        prior_loss = -(repeated_prior * F.log_softmax(pseudolabel_logits, dim=1)).sum(dim=1).mean()

        loss = mse + z_prior_lambda * z_reg * (1 + flip_ratio**2) + prior_lambda * (1 + flip_ratio**2) * prior_loss
        loss.backward()
        opt.step()

        with torch.no_grad():
            std = torch.sqrt(
                torch.tensor(lr * (decay_base ** step), device=device)
            )
            pseudolabel_logits.add_(std * torch.randn_like(pseudolabel_logits))
            z.add_(std * torch.randn_like(z))

    with torch.no_grad():
        q         = F.softmax(pseudolabel_logits, dim=1)
        posterior = q.view(N, n_sample, C).mean(dim=1)  # (N, class_size)

    return posterior


# ---------------------------------------------------------------------------
# GBF over all sequences
# ---------------------------------------------------------------------------

def run_gbf(
    model, images, labels, A,
    n_sample=10, n_steps=150,
    lr=0.03, decay_base=0.95, z_prior_lambda=0.25, prior_lambda=0.001,
    flip_ratio=0.0, device="cuda",
):
    """
    images: (N, T, 1, H, W)
    labels: (N, T)
    A:      (class_size, class_size)

    Returns accuracy (float) over all N*T timesteps.
    """
    N, T = labels.shape
    C    = model.class_size

    c = torch.full((N, C), 1.0 / C, device=device)

    all_probs, all_labels = [], []
    misclass_counter = Counter()

    for t in range(T):
        obs   = images[:, t].to(device)
        truth = labels[:, t].to(device)

        if flip_ratio > 0.0:
            obs = add_pixel_flip_noise(obs, flip_ratio)

        c_prior = bayesian_predict(A, c)
        c = cvae_update(
            model, obs, c_prior,
            n_sample=n_sample, n_steps=n_steps,
            lr=lr, decay_base=decay_base,
            z_prior_lambda=z_prior_lambda, prior_lambda=prior_lambda,
            flip_ratio=flip_ratio,
            device=device,
        )

        all_probs.append(c.cpu())
        all_labels.append(truth.cpu())

        preds = c.argmax(dim=1)
        for true, pred in zip(truth.cpu().numpy(), preds.cpu().numpy()):
            if true != pred:
                misclass_counter[(int(true), int(pred))] += 1

        if (t + 1) % 50 == 0:
            total   = sum(l.size(0) for l in all_labels)
            correct = sum(p.argmax(dim=1).eq(l).sum().item() for p, l in zip(all_probs, all_labels))
            print(f"  t={t+1:4d}/{T}  running accuracy: {correct / total:.4f}")

    all_probs  = torch.cat(all_probs,  dim=0)   # (N*T, class_size)
    all_labels = torch.cat(all_labels, dim=0)   # (N*T,)
    metrics = compute_and_print_metrics(all_probs, all_labels, misclass_counter)
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_model(model_path, latent_size, class_size, device):
    model = CVAE(28 * 28, latent_size, class_size).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Generative Bayesian Filter classifier (CVAE + transition matrix)")
    parser.add_argument("--model",          type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--latent",         type=int,   default=16)
    parser.add_argument("--class-size",     type=int,   default=4)
    parser.add_argument("--data",           type=str,   default=DEFAULT_DATA)
    parser.add_argument("--train-data",     type=str,   default="data/temporal_mnist_train.pt")
    parser.add_argument("--n-sample",       type=int,   default=10)
    parser.add_argument("--n-steps",        type=int,   default=150)
    parser.add_argument("--lr",             type=float, default=0.03)
    parser.add_argument(
        "--decay-base",
        type=float,
        default=0.95,
        help="Per-step multiplier on perturbation scale: lr * decay_base**step (same as cvae_classifier)",
    )
    parser.add_argument("--z-prior-lambda", type=float, default=0.25)
    parser.add_argument("--prior-lambda",   type=float, default=0.001,
                        help="Weight on soft cross-entropy loss toward transition prior")
    parser.add_argument("--flip-ratio",     type=float, default=0.2,
                        help="Fraction of pixels to flip as noise")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model:  {args.model}")
    print(f"latent={args.latent}  class_size={args.class_size}  prior_lambda={args.prior_lambda}  flip_ratio={args.flip_ratio}")

    model = load_model(args.model, args.latent, args.class_size, device)

    images, labels = load_sequences(args.data, device=device)
    N, T = labels.shape
    print(f"Sequences: N={N}  T={T}  total frames={N*T}")

    print(f"Estimating transition matrix A from training data...")
    A_np = estimate_transition_matrix(args.train_data, args.class_size)
    print(f"Transition matrix A (estimated):\n{A_np.round(4)}")
    A = torch.from_numpy(A_np).float().to(device)

    m = run_gbf(
        model, images, labels, A,
        n_sample=args.n_sample,
        n_steps=args.n_steps,
        lr=args.lr,
        decay_base=args.decay_base,
        z_prior_lambda=args.z_prior_lambda,
        prior_lambda=args.prior_lambda,
        flip_ratio=args.flip_ratio,
        device=device,
    )

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "gbf_classification_result.txt")
    with open(out_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name} flip_ratio={args.flip_ratio:.3f} prior_lambda={args.prior_lambda} "
            f"n_sample={args.n_sample} n_steps={args.n_steps} "
            f"decay_base={args.decay_base} "
            f"accuracy={m['accuracy']:.4f} coverage_75={m['coverage_75']:.4f} "
            f"brier={m['brier']:.4f} ece={m['ece']:.4f}\n"
        )
    print(f"Result saved to {out_path}")


if __name__ == "__main__":
    main()
