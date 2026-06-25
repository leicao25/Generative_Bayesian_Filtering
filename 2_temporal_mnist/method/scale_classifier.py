"""
Generative classification via maximum ELBO over candidate classes:

    y_hat = argmax_{c in {0,...,class_size-1}} ELBO(x, c)

Uses deterministic z = mu from the encoder (no sampling). Score:
    -(MSE_recon + beta * KLD); default beta=1 (standard ELBO, matches scale_train.py).
Use --beta only if the checkpoint was trained with weighted KL (e.g. cvae_train --beta 0.9).

Usage:
    python scale_classifier.py
    python scale_classifier.py --model models/scale_last.pt
    python scale_classifier.py --flip-ratio 0.1
"""

import argparse
import os
from collections import Counter

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cvae_train import CVAE, TemporalMNISTDataset
from utils import add_pixel_flip_noise, compute_and_print_metrics

DEFAULT_MODEL = os.path.join("models", "scale_last.pt")


def load_model(model_path, latent_size, class_size, device):
    model = CVAE(28 * 28, latent_size, class_size).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def elbo_scores(model, x, beta=1.0):
    """
    Compute per-sample ELBO score for every class.
    Uses deterministic z = mu (no reparameterization sampling).

    x:      (N, 1, 28, 28)
    beta:   KL weight (1.0 = standard CVAE; match scale_train or cvae_train).
    Returns (N, class_size)  -- higher score = more likely class
    """
    N = x.size(0)
    C = model.class_size
    device = x.device

    # tile x: (N*C, 1, 28, 28)
    x_rep = x.unsqueeze(1).expand(N, C, *x.shape[1:]).reshape(N * C, *x.shape[1:])
    # one-hot conditions: (N*C, class_size)
    c_rep = torch.eye(C, device=device).repeat(N, 1)

    with torch.no_grad():
        mu, logvar = model.encode(x_rep, c_rep)
        recon_x = model.decode(mu, c_rep)          # deterministic z = mu

        recon_loss = F.mse_loss(
            recon_x.view(N * C, -1),
            x_rep.view(N * C, -1),
            reduction='none',
        ).sum(dim=1)  # (N*C,) same scaling idea as sum over pixels
        kld = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)  # (N*C,)
        elbo = -(recon_loss + beta * kld)          # higher = better fit

    return elbo.view(N, C)                         # (N, class_size)


def evaluate(model, test_loader, device, flip_ratio=0.0, beta=1.0):
    all_probs, all_labels = [], []
    misclass_counter = Counter()

    for batch_idx, (data, labels) in enumerate(test_loader):
        data, labels = data.to(device), labels.to(device)
        if flip_ratio > 0.0:
            data = add_pixel_flip_noise(data, flip_ratio)

        scores = elbo_scores(model, data, beta=beta)   # (N, class_size)
        probs  = F.softmax(scores, dim=1)              # convert ELBO scores to probs
        preds  = probs.argmax(dim=1)

        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

        for true, pred in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            if true != pred:
                misclass_counter[(int(true), int(pred))] += 1

        if (batch_idx + 1) % 5 == 0:
            total = sum(l.size(0) for l in all_labels)
            correct = sum(p.argmax(dim=1).eq(l).sum().item() for p, l in zip(all_probs, all_labels))
            print(f"  [{total}] running accuracy: {correct / total:.4f}")

    all_probs  = torch.cat(all_probs,  dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    metrics = compute_and_print_metrics(all_probs, all_labels, misclass_counter)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="CVAE max-ELBO classifier on temporal MNIST test set")
    parser.add_argument("--model",      type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--latent",     type=int,   default=16)
    parser.add_argument("--class-size", type=int,   default=4)
    parser.add_argument("--data",       type=str,   default="data/temporal_mnist_test.pt")
    parser.add_argument("--batch-size", type=int,   default=256)
    parser.add_argument("--flip-ratio", type=float, default=0.05,
                        help="Fraction of pixels to flip as noise, e.g. 0.1 = 10%%")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="KL multiplier in -(recon + beta * KLD); 1.0 matches scale_train")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model:  {args.model}")
    print(f"latent_size={args.latent}  class_size={args.class_size}  "
          f"beta={args.beta}  flip_ratio={args.flip_ratio}")

    model = load_model(args.model, args.latent, args.class_size, device)

    test_loader = DataLoader(
        TemporalMNISTDataset(args.data),
        batch_size=args.batch_size, shuffle=False, num_workers=1, pin_memory=True,
    )
    print(f"Test samples: {len(test_loader.dataset)}")

    m = evaluate(model, test_loader, device,
                 flip_ratio=args.flip_ratio, beta=args.beta)

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "scale_classification_result.txt")
    with open(out_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name} beta={args.beta} flip_ratio={args.flip_ratio:.3f} "
            f"accuracy={m['accuracy']:.4f} coverage_75={m['coverage_75']:.4f} "
            f"brier={m['brier']:.4f} ece={m['ece']:.4f}\n"
        )
    print(f"Result saved to {out_path}")


if __name__ == "__main__":
    main()
