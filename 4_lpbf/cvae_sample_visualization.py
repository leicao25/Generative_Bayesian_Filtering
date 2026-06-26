"""Visualize LPBF CVAE reconstructions and samples."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "method"))

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from cvae_train import ConditionalVAE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample from a trained Conditional VAE (LPBF).")
    parser.add_argument("--model-path", type=Path, default=Path("outputs/cvae_train/final_model.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cvae_sampling"))
    parser.add_argument("--num-samples", type=int, default=4, help="Number of samples to generate per label.")
    parser.add_argument("--frames-per-row", type=int, default=10, help="How many evenly-spaced frames to display per sample.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(model_path: Path, device: torch.device) -> tuple[ConditionalVAE, float, float]:
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model = ConditionalVAE(
        input_channels=ckpt["input_channels"],
        num_classes=ckpt["num_classes"],
        latent_dim=ckpt["latent_dim"],
        input_size=tuple(ckpt["input_size"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, float(ckpt["mean"]), float(ckpt["std"])


def sample_for_label(
    model: ConditionalVAE,
    label: int,
    num_samples: int,
    mean: float,
    std: float,
    device: torch.device,
) -> np.ndarray:
    """Returns shape (num_samples, depth, H, W) in original pixel scale."""
    with torch.no_grad():
        z = torch.randn(num_samples, model.latent_dim, device=device)
        label_tensor = torch.full((num_samples,), label, dtype=torch.long, device=device)
        label_oh = F.one_hot(label_tensor, num_classes=model.num_classes).float()
        recon = model.decode(z, label_oh)          # (N, depth, H, W), normalized
    recon_np = recon.cpu().numpy()
    return recon_np * std + mean                   # denormalize to original pixel scale


def save_sample_grid(
    sequences: np.ndarray,
    frames_per_row: int,
    label: int,
    output_dir: Path,
) -> None:
    """
    sequences: (N, depth, H, W)
    Saves one PNG per sample showing evenly-spaced frames in a row.
    """
    n_samples, depth, h, w = sequences.shape
    frame_indices = np.linspace(0, depth - 1, frames_per_row, dtype=int)

    label_dir = output_dir / f"label{label}"
    label_dir.mkdir(parents=True, exist_ok=True)

    for i, seq in enumerate(sequences):
        fig, axes = plt.subplots(1, frames_per_row, figsize=(frames_per_row * 1.5, 2.2))
        vmin, vmax = seq.min(), seq.max()
        for ax, fidx in zip(axes, frame_indices):
            ax.imshow(seq[fidx], cmap="inferno", vmin=vmin, vmax=vmax)
            ax.set_title(f"f{fidx}", fontsize=6)
            ax.axis("off")
        fig.suptitle(f"Label {label} — sample {i}", fontsize=8)
        fig.tight_layout()
        fig.savefig(label_dir / f"sample_{i:03d}.png", dpi=150)
        plt.close(fig)


def save_comparison(
    seqs0: np.ndarray,
    seqs1: np.ndarray,
    frames_per_row: int,
    output_dir: Path,
) -> None:
    """
    Side-by-side comparison: first sample of each label.
    Rows = labels, columns = frames.
    """
    depth = seqs0.shape[1]
    frame_indices = np.linspace(0, depth - 1, frames_per_row, dtype=int)

    fig, axes = plt.subplots(2, frames_per_row, figsize=(frames_per_row * 1.5, 4))

    for row, (seq, lbl) in enumerate([(seqs0[0], 0), (seqs1[0], 1)]):
        vmin, vmax = seq.min(), seq.max()
        for col, fidx in enumerate(frame_indices):
            ax = axes[row, col]
            ax.imshow(seq[fidx], cmap="inferno", vmin=vmin, vmax=vmax)
            if col == 0:
                ax.set_ylabel(f"Label {lbl}", fontsize=8)
            ax.set_title(f"f{fidx}", fontsize=6)
            ax.axis("off")

    fig.suptitle("CVAE Generated Samples — Label 0 (no bubble) vs Label 1 (bubble)", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=150)
    plt.close(fig)
    print(f"Saved comparison → {output_dir / 'comparison.png'}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, mean, std = load_model(args.model_path, device)
    print(
        f"Loaded model — input_channels={model.input_channels}, "
        f"input_size={model.input_size}, latent_dim={model.latent_dim}, "
        f"num_classes={model.num_classes}"
    )
    print(f"Dataset stats: mean={mean:.4f}, std={std:.4f}")

    print(f"Generating {args.num_samples} samples for each label...")
    seqs0 = sample_for_label(model, label=0, num_samples=args.num_samples, mean=mean, std=std, device=device)
    seqs1 = sample_for_label(model, label=1, num_samples=args.num_samples, mean=mean, std=std, device=device)

    save_sample_grid(seqs0, args.frames_per_row, label=0, output_dir=args.output_dir)
    save_sample_grid(seqs1, args.frames_per_row, label=1, output_dir=args.output_dir)
    print(f"Saved per-sample grids → {args.output_dir}/label0/  and  {args.output_dir}/label1/")

    save_comparison(seqs0, seqs1, args.frames_per_row, args.output_dir)

    np.save(args.output_dir / "generated_label0.npy", seqs0)
    np.save(args.output_dir / "generated_label1.npy", seqs1)
    print(f"Saved raw arrays → generated_label0.npy, generated_label1.npy")


if __name__ == "__main__":
    main()
