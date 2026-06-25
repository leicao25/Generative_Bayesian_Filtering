"""
Plot real vs GBF-generative-model beat samples by AAMI class.

Layout: 2 rows × 5 columns
  Row 1 — 3 random real beats per class from the training NPZ (raw MLII segments)
  Row 2 — 3 beats per class sampled from the CVAE decoder  z ~ N(0,I),  c = one-hot(y)

Output: figures/beat_samples_real_vs_gen.png  and  .pdf  (default)
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "method"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from cvae_train import CVAE, one_hot
from gbf_classifier import DEFAULT_MODEL, load_model
from nn_train import CLASS_NAMES, NUM_CLASSES

DATASET_ROOT = Path("dataset")
DEFAULT_OUT  = Path("figures/beat_samples_real_vs_gen.png")
RANDOM_SEED  = 45
N_PER_CLASS  = 3
FS           = 360
BEFORE       = 99

CLASS_COLORS = ["#2196F3", "#4CAF50", "#F44336", "#FF9800", "#9C27B0"]
LINE_ALPHAS  = [1.0, 0.75, 0.55]
TITLE_FONTSIZE  = 16
YLABEL_FONTSIZE = 16


def sample_real_beats(
    npz_path: Path,
    n_per_class: int,
    seed: int,
) -> dict[int, list[np.ndarray]]:
    """Return n_per_class raw beat waveforms for each AAMI class."""
    data    = np.load(npz_path, allow_pickle=True)
    records = list(data["records"])
    rng     = random.Random(seed)

    class_beats: dict[int, list[np.ndarray]] = {i: [] for i in range(NUM_CLASSES)}
    for rec in records:
        beats  = data[f"beats_{rec}"]
        labels = data[f"labels_{rec}"]
        for cls in range(NUM_CLASSES):
            idx = np.where(labels == cls)[0]
            if idx.size:
                class_beats[cls].append(beats[idx])

    class_pool: dict[int, np.ndarray] = {}
    for cls, parts in class_beats.items():
        if parts:
            class_pool[cls] = np.concatenate(parts, axis=0)

    samples: dict[int, list[np.ndarray]] = {}
    for cls in range(NUM_CLASSES):
        pool = class_pool.get(cls, np.empty((0, 0)))
        if len(pool) == 0:
            print(f"  WARNING: no real beats for class {CLASS_NAMES[cls]}")
            samples[cls] = [np.zeros(280)] * n_per_class
        else:
            chosen = rng.sample(range(len(pool)), k=min(n_per_class, len(pool)))
            if len(chosen) < n_per_class:
                chosen += rng.choices(range(len(pool)), k=n_per_class - len(chosen))
            samples[cls] = [pool[i] for i in chosen]
    return samples


@torch.no_grad()
def generate_beats(
    model: CVAE,
    n_per_class: int,
    seed: int,
    device: torch.device,
) -> dict[int, list[np.ndarray]]:
    """Sample beats from the CVAE prior: decode(z, one_hot(y)), z ~ N(0, I)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    samples: dict[int, list[np.ndarray]] = {}
    for cls in range(NUM_CLASSES):
        z = torch.randn(n_per_class, model.latent_size, generator=gen, device=device)
        labels = torch.full((n_per_class,), cls, dtype=torch.long, device=device)
        c = one_hot(labels, NUM_CLASSES)
        beats = model.decode(z, c).squeeze(1).cpu().numpy()
        samples[cls] = [beats[i] for i in range(n_per_class)]
    return samples


def _plot_row(
    axes_row: np.ndarray,
    beat_dict: dict[int, list[np.ndarray]],
    t_ms: np.ndarray,
    ylabel: str,
    show_col_titles: bool = False,
) -> None:
    for col, cls in enumerate(range(NUM_CLASSES)):
        ax    = axes_row[col]
        color = CLASS_COLORS[cls]
        for i, beat in enumerate(beat_dict[cls]):
            ax.plot(
                t_ms, beat,
                color=color,
                linewidth=1.0,
                alpha=LINE_ALPHAS[i % len(LINE_ALPHAS)],
            )
        ax.axvline(BEFORE / FS * 1000, color="gray", linewidth=0.6,
                   linestyle="--", alpha=0.6)
        ax.set_xlim(t_ms[0], t_ms[-1])
        ax.set_yticks([])
        ax.set_xticks([])
        ax.tick_params(labelsize=10, bottom=False)
        if show_col_titles:
            ax.set_title(CLASS_NAMES[cls], fontsize=TITLE_FONTSIZE,
                         fontweight="bold", color=color)
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=YLABEL_FONTSIZE, fontweight="bold")


def plot_figure(
    real: dict[int, list[np.ndarray]],
    generated: dict[int, list[np.ndarray]],
    out_path: Path,
) -> None:
    t_ms = np.arange(280) / FS * 1000

    fig, axes = plt.subplots(
        2, NUM_CLASSES,
        figsize=(NUM_CLASSES * 2.6, 5.0),
        sharex=True,
    )
    _plot_row(axes[0], real, t_ms, "Dataset", show_col_titles=True)
    _plot_row(axes[1], generated, t_ms, "Generated")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved  {out_path}")
    print(f"Saved  {pdf_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot real vs CVAE-generated beats (2×5 grid, 3 per class)")
    parser.add_argument("--data",       type=str, default=str(DATASET_ROOT / "mitbih_train.npz"),
                        help="NPZ file for real beat sampling")
    parser.add_argument("--model",      type=str, default=DEFAULT_MODEL,
                        help="CVAE checkpoint (GBF observation model)")
    parser.add_argument("--latent",     type=int, default=32,
                        help="CVAE latent dimension (must match checkpoint)")
    parser.add_argument("--n-per-class", type=int, default=N_PER_CLASS,
                        help="Beats to draw / generate per class")
    parser.add_argument("--seed",       type=int, default=RANDOM_SEED)
    parser.add_argument("--out",        type=str, default=str(DEFAULT_OUT))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Model  : {args.model}")

    real = sample_real_beats(Path(args.data), args.n_per_class, args.seed)
    model = load_model(args.model, args.latent, device)
    generated = generate_beats(model, args.n_per_class, args.seed + 1, device)

    plot_figure(real, generated, Path(args.out))


if __name__ == "__main__":
    main()
