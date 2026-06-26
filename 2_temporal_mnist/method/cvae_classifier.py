"""CVAE Bayes classifier."""

import argparse
import os
from collections import Counter

import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cvae_train import CVAE, TemporalMNISTDataset, one_hot
from utils import add_pixel_flip_noise, compute_and_print_metrics

DEFAULT_MODEL = os.path.join("models", "cvae_best.pt")


def load_model(model_path, latent_size, class_size, device):
    model = CVAE(28 * 28, latent_size, class_size).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def classification(
    model,
    test_loader,
    device,
    n_sample=15,
    n_steps=250,
    lr=1e-2,
    decay_base=0.95,
    z_prior_lambda=0.5,
    flip_ratio=0.0,
):
    model.eval()
    all_probs, all_labels = [], []
    misclass_counter = Counter()

    for batch_idx, (data, labels) in enumerate(test_loader):
        data, labels = data.to(device), labels.to(device)
        if flip_ratio > 0.0:
            data = add_pixel_flip_noise(data, flip_ratio)
        bs = data.size(0)

        repeated_data = data.repeat_interleave(n_sample, dim=0)

        pseudolabel_logits = torch.zeros(
            bs * n_sample, model.class_size, device=device, requires_grad=True,
        )

        with torch.no_grad():
            init_c = F.softmax(pseudolabel_logits, dim=1)
            mu_z, logvar_z = model.encode(repeated_data, init_c)
            z_init = mu_z + torch.exp(0.5 * logvar_z) * torch.randn_like(mu_z)
        z = z_init.detach().requires_grad_(True)

        opt = optim.AdamW([pseudolabel_logits, z], lr=lr)

        for step in range(n_steps):
            opt.zero_grad()
            normalized_pseudolabels = F.softmax(pseudolabel_logits, dim=1)
            recon_batch = model.decode(z, normalized_pseudolabels)
            mse = F.mse_loss(recon_batch, repeated_data, reduction='mean')
            z_reg = 0.5 * (z ** 2).mean()
            loss = mse + z_prior_lambda * z_reg * (1 + flip_ratio**2)
            loss.backward()
            opt.step()
            with torch.no_grad():
                std = torch.sqrt(
                    torch.tensor(lr * (decay_base ** step), device=device)
                )
                pseudolabel_logits.add_(std * torch.randn_like(pseudolabel_logits))
                z.add_(std * torch.randn_like(z))

        with torch.no_grad():
            normalized_pseudolabels = F.softmax(pseudolabel_logits, dim=1)
            probs = normalized_pseudolabels.view(bs, n_sample, model.class_size).mean(dim=1)

        preds = probs.argmax(dim=1)
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

        for true, pred in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            if true != pred:
                misclass_counter[(int(true), int(pred))] += 1

        if (batch_idx + 1) % 5 == 0:
            correct_so_far = sum(p.argmax(dim=1).eq(l).sum().item()
                                 for p, l in zip(all_probs, all_labels))
            total_so_far   = sum(l.size(0) for l in all_labels)
            print(f"  [{total_so_far}] running accuracy: {correct_so_far / total_so_far:.4f}")

    all_probs  = torch.cat(all_probs,  dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    metrics = compute_and_print_metrics(all_probs, all_labels, misclass_counter)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Classify MNIST test set using trained CVAE")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Path to .pt model file")
    parser.add_argument("--latent", type=int, default=16, help="Latent size (must match training)")
    parser.add_argument("--class-size", type=int, default=4, help="Class size (must match training)")
    parser.add_argument("--data", type=str, default="data/temporal_mnist_test.pt", help="Test dataset path")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-sample", type=int, default=15)
    parser.add_argument("--n-steps", type=int, default=250)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument(
        "--decay-base",
        type=float,
        default=0.95,
        help="Per-step multiplier on perturbation scale: lr * decay_base**step",
    )
    parser.add_argument("--z-prior-lambda", type=float, default=0.5)
    parser.add_argument("--flip-ratio", type=float, default=0.3,
                        help="Fraction of pixels to flip as noise, e.g. 0.1 = 10%%")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"latent_size={args.latent}, class_size={args.class_size}")

    model = load_model(args.model, args.latent, args.class_size, device)

    test_loader = DataLoader(
        TemporalMNISTDataset(args.data),
        batch_size=args.batch_size, shuffle=False, num_workers=1, pin_memory=True,
    )
    print(f"Test samples: {len(test_loader.dataset)}")
    if args.flip_ratio > 0.0:
        print(f"Pixel flip noise: {args.flip_ratio * 100:.1f}%")

    m = classification(
        model, test_loader, device,
        n_sample=args.n_sample,
        n_steps=args.n_steps,
        lr=args.lr,
        decay_base=args.decay_base,
        z_prior_lambda=args.z_prior_lambda,
        flip_ratio=args.flip_ratio,
    )

    out_path = os.path.join("results", "classification_result.txt")
    os.makedirs("results", exist_ok=True)
    with open(out_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name} flip_ratio={args.flip_ratio:.3f} "
            f"accuracy={m['accuracy']:.4f} coverage_75={m['coverage_75']:.4f} "
            f"brier={m['brier']:.4f} ece={m['ece']:.4f} "
            f"n_sample={args.n_sample} n_steps={args.n_steps}\n"
        )
    print(f"Result saved to {out_path}")


if __name__ == "__main__":
    main()
