"""
Train a 1-D CNN beat classifier on MIT-BIH / AAMI data.

Input  : dataset/mitbih_train.npz  (produced by dataset_generation.py)
Output : models/ecg_nn_epoch{N}.pt
         results/nn_metrics.txt
"""

import os

import numpy as np
import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']
NUM_CLASSES  = 5


# ── Dataset ───────────────────────────────────────────────────────────────────

class MITBIHDataset(Dataset):
    """
    Load all beats from a mitbih_*.npz file (produced by dataset_generation.py).

    Each beat is returned as a [1, 280] float32 tensor (channel-first for Conv1d).
    Per-beat z-score normalisation is applied so amplitude differences between
    records do not bias the classifier.
    """

    def __init__(self, npz_path: str):
        d = np.load(npz_path, allow_pickle=True)
        beats_parts:  list[np.ndarray] = []
        labels_parts: list[np.ndarray] = []
        for rec in d["records"]:
            beats_parts.append(d[f"beats_{rec}"])
            labels_parts.append(d[f"labels_{rec}"])

        beats  = np.concatenate(beats_parts,  axis=0).astype(np.float32)  # [N, 280]
        labels = np.concatenate(labels_parts, axis=0).astype(np.int64)    # [N]

        # Per-beat z-score (zero mean, unit variance)
        mu  = beats.mean(axis=1, keepdims=True)
        sig = beats.std( axis=1, keepdims=True) + 1e-8
        beats = (beats - mu) / sig

        self.beats  = torch.from_numpy(beats).unsqueeze(1)  # [N, 1, 280]
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.beats[idx], self.labels[idx]


# ── Model ─────────────────────────────────────────────────────────────────────

class CNN1DClassifier(nn.Module):
    """
    Four-block 1-D CNN for ECG beat classification.

    Architecture (input [B, 1, 280]):
      Block 1: Conv1d(1→32,   k=7) + BN + ReLU + MaxPool(2) → [B, 32,  140]
      Block 2: Conv1d(32→64,  k=5) + BN + ReLU + MaxPool(2) → [B, 64,   70]
      Block 3: Conv1d(64→128, k=3) + BN + ReLU + MaxPool(2) → [B, 128,  35]
      Block 4: Conv1d(128→256,k=3) + BN + ReLU              → [B, 256,  35]
      AdaptiveAvgPool1d(1)                                   → [B, 256,   1]
      Flatten → Dropout(0.5) → Linear(256, num_classes)
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()

        def block(in_ch: int, out_ch: int, k: int, pool: bool = True) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.Conv1d(in_ch, out_ch, k, padding=k // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool1d(2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            block(1,   32,  7),
            block(32,  64,  5),
            block(64,  128, 3),
            block(128, 256, 3, pool=False),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ── Helpers ───────────────────────────────────────────────────────────────────

def compute_class_weights(dataset: MITBIHDataset) -> torch.Tensor:
    """Inverse-frequency weights to counter AAMI class imbalance (N ≈ 85%)."""
    labels = dataset.labels.numpy()
    counts = np.array([(labels == i).sum() for i in range(NUM_CLASSES)], dtype=float)
    counts = np.where(counts == 0, 1.0, counts)
    weights = len(labels) / (NUM_CLASSES * counts)
    return torch.tensor(weights, dtype=torch.float32)


# ── Training loop ─────────────────────────────────────────────────────────────

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 512*16
    epochs     = 500
    lr         = 5e-4

    train_dataset = MITBIHDataset("dataset/mitbih_train.npz")
    train_loader  = DataLoader(
        train_dataset,
        batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True,
    )

    os.makedirs("models",  exist_ok=True)
    os.makedirs("results", exist_ok=True)

    model         = CNN1DClassifier(num_classes=NUM_CLASSES).to(device)
    class_weights = compute_class_weights(train_dataset).to(device)
    optimizer     = optim.Adam(model.parameters(), lr=lr)
    scheduler     = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6,
    )

    print(f"Device       : {device}")
    print(f"Train beats  : {len(train_dataset):,}")
    print(f"Class weights: { {n: round(float(w), 3) for n, w in zip(CLASS_NAMES, class_weights.cpu())} }")

    metrics_path = os.path.join("results", "nn_metrics.txt")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for beats, labels in train_loader:
            beats, labels = beats.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(beats), labels, weight=class_weights)
            loss.backward()
            epoch_loss += loss.item() * len(labels)
            optimizer.step()

        epoch_loss /= len(train_dataset)
        scheduler.step(epoch_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:03d}/{epochs} | loss={epoch_loss:.4f} | lr={current_lr:.2e}")
        with open(metrics_path, "a") as f:
            f.write(f"epoch={epoch:03d} loss={epoch_loss:.4f} lr={current_lr:.2e}\n")

    save_path = os.path.join("models", f"ecg_nn_epoch{epochs}.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\nModel saved → {save_path}")


if __name__ == "__main__":
    main()
