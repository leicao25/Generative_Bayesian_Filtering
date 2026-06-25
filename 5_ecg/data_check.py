"""
Visualise random beat examples for each AAMI class (N, S, V, F, Q).
Also prints train/test class distributions and empirical transition matrices.

Outputs
-------
  dataset/beat_samples.png   — beat waveform grid (train split)
  stdout                     — per-class percentages and 5×5 transition matrices
"""

from pathlib import Path
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASET_ROOT = Path("./dataset")
RANDOM_SEED  = 42
N_SAMPLES    = 10         # columns
FS           = 360        # Hz
BEFORE       = 99         # samples before R-peak (used to mark it)

CLASS_NAMES  = ['N', 'S', 'V', 'F', 'Q']
CLASS_LABELS = {
    'N': 'N – Normal',
    'S': 'S – Supraventricular',
    'V': 'V – Ventricular',
    'F': 'F – Fusion',
    'Q': 'Q – Paced / Unclassifiable',
}
CLASS_COLORS = ['#2196F3', '#4CAF50', '#F44336', '#FF9800', '#9C27B0']


def load_all_labels(npz_path: Path) -> np.ndarray:
    """Concatenate per-record labels (temporal order preserved within each record)."""
    data    = np.load(npz_path, allow_pickle=True)
    records = list(data["records"])
    return np.concatenate([data[f"labels_{rec}"] for rec in records])


def print_distribution(labels: np.ndarray, split: str) -> None:
    total = len(labels)
    print(f"\n=== {split} Set Distribution  (total beats = {total:,}) ===")
    for i, name in enumerate(CLASS_NAMES):
        count = int((labels == i).sum())
        pct   = count / total * 100 if total else 0.0
        print(f"  {name}: {count:>8,}  ({pct:.2f}%)")


def print_transition_matrix(T: np.ndarray, split: str) -> None:
    print(f"\n=== {split} Empirical Transition Matrix  (row = from-state, col = to-state) ===")
    print("        " + "".join(f"  {n:^8}" for n in CLASS_NAMES))
    for i, name in enumerate(CLASS_NAMES):
        row = "  ".join(f"{T[i, j]:.5f}" for j in range(len(CLASS_NAMES)))
        print(f"  {name}   [ {row} ]")


def print_dataset_stats() -> None:
    """Print class percentages and transition matrices for train and test splits."""
    for split, fname in [("Train", "mitbih_train.npz"), ("Test", "mitbih_test.npz")]:
        path = DATASET_ROOT / fname
        data = np.load(path, allow_pickle=True)
        labels = load_all_labels(path)
        print_distribution(labels, split)
        print_transition_matrix(data["T"], split)


def plot_beat_samples() -> None:
    """Draw a 5-row × N_SAMPLES-col grid and save to dataset/beat_samples.png."""
    data    = np.load(DATASET_ROOT / "mitbih_train.npz", allow_pickle=True)
    records = list(data["records"])

    class_beats: dict[int, list[np.ndarray]] = {i: [] for i in range(len(CLASS_NAMES))}
    for rec in records:
        beats  = data[f"beats_{rec}"]
        labels = data[f"labels_{rec}"]
        for cls in range(len(CLASS_NAMES)):
            idx = np.where(labels == cls)[0]
            if idx.size:
                class_beats[cls].append(beats[idx])

    class_pool: dict[int, np.ndarray] = {}
    for cls, parts in class_beats.items():
        if parts:
            class_pool[cls] = np.concatenate(parts, axis=0)

    rng = random.Random(RANDOM_SEED)
    samples: dict[int, list[np.ndarray]] = {}
    for cls in range(len(CLASS_NAMES)):
        pool = class_pool.get(cls, np.empty((0, 0)))
        if len(pool) == 0:
            print(f"  WARNING: no beats found for class {CLASS_NAMES[cls]}")
            samples[cls] = [np.zeros(280)] * N_SAMPLES
        else:
            chosen = rng.choices(range(len(pool)), k=N_SAMPLES)
            samples[cls] = [pool[i] for i in chosen]

    t = np.arange(280) / FS * 1000

    fig, axes = plt.subplots(
        len(CLASS_NAMES), N_SAMPLES,
        figsize=(N_SAMPLES * 2.8, len(CLASS_NAMES) * 2.2),
        sharex=True,
    )
    fig.suptitle("MIT-BIH Beat Samples by AAMI Class  (train split)",
                 fontsize=13, fontweight="bold", y=1.01)

    for row, cls in enumerate(range(len(CLASS_NAMES))):
        color = CLASS_COLORS[row]
        for col in range(N_SAMPLES):
            ax = axes[row][col]
            beat = samples[cls][col]
            ax.plot(t, beat, color=color, linewidth=0.9)
            ax.axvline(BEFORE / FS * 1000, color="gray", linewidth=0.6,
                       linestyle="--", alpha=0.7)
            ax.set_xlim(t[0], t[-1])
            ax.tick_params(labelsize=6)
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(CLASS_LABELS[CLASS_NAMES[cls]],
                              fontsize=8, fontweight="bold", color=color)
            if row == len(CLASS_NAMES) - 1:
                ax.set_xlabel("ms", fontsize=7)
            if row == 0:
                ax.set_title(f"Sample {col + 1}", fontsize=8)

    fig.tight_layout()
    out_path = DATASET_ROOT / "beat_samples.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved  {out_path}")


if __name__ == "__main__":
    print_dataset_stats()
    plot_beat_samples()
