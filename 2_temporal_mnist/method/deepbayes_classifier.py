"""
DeepBayes GBZ (model F) - Bayes classifier on test set.

Classification rule (ELBO-based Bayes classifier):
  For each class c in {0,...,class_size-1}:
    y_c = one_hot(c)
    ELBO_c(x) = E_{z~q(z|x,y_c)}[ log p(x|z) + log p(y_c|z) - log q(z|x,y_c) + log p(z) ]
              ≈ Importance sampling estimate with K samples (log-space logsumexp - log K)
  Predict: y* = argmax_c ELBO_c(x)
"""
import argparse
import os
from collections import Counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cvae_train import TemporalMNISTDataset
from deepbayes_train import GBZ
from utils import add_pixel_flip_noise, compute_and_print_metrics

DEFAULT_MODEL = os.path.join("models", "deepbayes_epoch1000.pt")


def load_model(model_path, class_size, latent_size, dim_h, device):
    model = GBZ(class_size=class_size, latent_size=latent_size, dim_h=dim_h).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def elbo_per_class(model, x, c_idx, K, device):
    """
    Compute IS estimate (log domain) for class c_idx given images x.

    x:     (N, 1, 28, 28)
    c_idx: int, class index
    Returns: (N,) tensor of log ( (1/K) sum_k p(x,z^k,y_c)/q(z^k|x,y_c) ) up to modeling choices
    """
    N = x.size(0)
    c = torch.zeros(N, model.class_size, device=device)
    c[:, c_idx] = 1.0

    x_rep = x.repeat_interleave(K, dim=0)
    c_rep = c.repeat_interleave(K, dim=0)

    with torch.no_grad():
        mu, logvar = model.encode(x_rep, c_rep)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)

        recon_x = model.decode(z)
        logp_x = -F.mse_loss(
            recon_x.view(N * K, -1),
            x_rep.view(N * K, -1),
            reduction='none',
        ).sum(dim=1)

        logit_y = model.pyz(z)
        logp_y = F.log_softmax(logit_y, dim=1)[:, c_idx]

        log_pz = -0.5 * z.pow(2).sum(dim=1)

        log_qz = -0.5 * (((z - mu) / std).pow(2) + logvar).sum(dim=1)

        elbo_k = logp_x + logp_y + log_pz - log_qz

        elbo_k = elbo_k.view(N, K)
        elbo = torch.logsumexp(elbo_k, dim=1) - torch.log(
            torch.tensor(K, dtype=torch.float32, device=device)
        )

    return elbo


def classification(model, test_loader, device, K=10, flip_ratio=0.0):
    model.eval()
    all_probs, all_labels = [], []
    misclass_counter = Counter()

    for batch_idx, (data, labels) in enumerate(test_loader):
        data, labels = data.to(device), labels.to(device)
        if flip_ratio > 0.0:
            data = add_pixel_flip_noise(data, flip_ratio)

        elbos = torch.stack(
            [elbo_per_class(model, data, c, K, device) for c in range(model.class_size)],
            dim=1,
        )
        probs = F.softmax(elbos, dim=1)
        preds = probs.argmax(dim=1)

        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

        for true, pred in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            if true != pred:
                misclass_counter[(int(true), int(pred))] += 1

        if (batch_idx + 1) % 5 == 0:
            total = sum(l.size(0) for l in all_labels)
            correct = sum(
                p.argmax(dim=1).eq(l).sum().item()
                for p, l in zip(all_probs, all_labels)
            )
            print(f"  [{total}] running accuracy: {correct / total:.4f}")

    all_probs = torch.cat(all_probs, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    metrics = compute_and_print_metrics(all_probs, all_labels, misclass_counter)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="DeepBayes GBZ Bayes classifier on test set")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--class-size", type=int, default=4)
    parser.add_argument("--latent", type=int, default=64)
    parser.add_argument("--dim-h", type=int, default=256)
    parser.add_argument("--data", type=str, default="data/temporal_mnist_test.pt")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--K", type=int, default=5,
                        help="Number of importance samples per class")
    parser.add_argument("--flip-ratio", type=float, default=0,
                        help="Fraction of pixels to flip as noise, e.g. 0.1 = 10%%")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"K={args.K}, flip_ratio={args.flip_ratio}")

    model = load_model(args.model, args.class_size, args.latent, args.dim_h, device)

    test_loader = DataLoader(
        TemporalMNISTDataset(args.data),
        batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )
    print(f"Test samples: {len(test_loader.dataset)}")

    m = classification(model, test_loader, device, K=args.K, flip_ratio=args.flip_ratio)

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "deepbayes_classification_result.txt")
    with open(out_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name} K={args.K} flip_ratio={args.flip_ratio:.3f} "
            f"accuracy={m['accuracy']:.4f} coverage_75={m['coverage_75']:.4f} "
            f"brier={m['brier']:.4f} ece={m['ece']:.4f}\n"
        )
    print(f"Result saved to {out_path}")


if __name__ == "__main__":
    main()
