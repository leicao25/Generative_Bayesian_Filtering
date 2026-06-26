"""Train 3D CNN on LPBF volumes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cvae_train import filter_by_sample_id_range, load_infos, set_seed, summarize_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a 3D CNN for LPBF plate classification (nn_train).")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/nn_train"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--train-min-sample-id", type=int, default=1)
    parser.add_argument("--train-max-sample-id", type=int, default=65)
    return parser.parse_args()


class NIRDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, mean: float, std: float) -> None:
        x = x.astype(np.float32)
        x = (x - mean) / std
        self.x = torch.from_numpy(x).unsqueeze(1)
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class Binary3DCNN(nn.Module):
    def __init__(self, dropout3d: float = 0.1, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout3d),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout3d),
            nn.MaxPool3d(kernel_size=2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout3d),
            nn.MaxPool3d(kernel_size=2),
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x).squeeze(1)


def build_train_val_splits(
    dataset_dir: Path,
    train_min_sample_id: int,
    train_max_sample_id: int,
    val_ratio: float,
    seed: int,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, object]]:
    x_path = dataset_dir / "X.npy"
    y_path = dataset_dir / "y.npy"
    infos_path = dataset_dir / "infos.json"
    missing_paths = [path for path in [x_path, y_path, infos_path] if not path.exists()]
    if missing_paths:
        missing_text = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Missing dataset files: {missing_text}")

    x = np.load(x_path)
    y = np.load(y_path).astype(np.int64)
    infos = load_infos(infos_path)

    train_x, train_y, train_infos = filter_by_sample_id_range(
        x,
        y,
        infos,
        min_sample_id=train_min_sample_id,
        max_sample_id=train_max_sample_id,
    )

    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")

    train_idx, val_idx = train_test_split(
        np.arange(len(train_y)),
        test_size=val_ratio,
        stratify=train_y,
        random_state=seed,
    )

    splits = {
        "train": (train_x[train_idx], train_y[train_idx]),
        "val": (train_x[val_idx], train_y[val_idx]),
    }
    split_summary = {
        "train_source": summarize_split(train_y, train_infos),
        "train": summarize_split(train_y[train_idx], [train_infos[i] for i in train_idx]),
        "val": summarize_split(train_y[val_idx], [train_infos[i] for i in val_idx]),
    }
    return splits, split_summary


def create_dataloaders(
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    num_workers: int,
) -> tuple[dict[str, DataLoader], float, float]:
    train_x, _ = splits["train"]
    mean = float(train_x.mean())
    std = float(train_x.std())
    if std == 0:
        std = 1.0

    datasets = {
        name: NIRDataset(split_x, split_y, mean=mean, std=std)
        for name, (split_x, split_y) in splits.items()
    }
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }
    return loaders, mean, std


def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(inputs)
            loss = criterion(logits, targets)
            probs = torch.sigmoid(logits)

            losses.append(loss.item())
            all_targets.append(targets.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    y_pred = (y_prob >= threshold).astype(np.int64)
    y_true_int = y_true.astype(np.int64)
    cm = confusion_matrix(y_true_int, y_pred, labels=[0, 1])
    class_f1 = f1_score(y_true_int, y_pred, labels=[0, 1], average=None, zero_division=0)

    metrics = {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": float(accuracy_score(y_true_int, y_pred)),
        "precision": float(precision_score(y_true_int, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_int, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_int, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "class_f1": class_f1.tolist(),
    }

    if len(np.unique(y_true_int)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true_int, y_prob))
    else:
        metrics["roc_auc"] = float("nan")

    return metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    losses: list[float] = []

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return float(np.mean(losses)) if losses else 0.0


def _format_confusion_block(split: str, metrics: dict[str, float]) -> list[str]:
    cm = np.array(metrics["confusion_matrix"], dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    lines = [f"[{split}] raw confusion matrix | normalized confusion matrix"]
    for raw_row, norm_row in zip(cm.astype(np.int64), normalized):
        lines.append(
            f"{raw_row[0]:6d} {raw_row[1]:6d}    |"
            f"    {norm_row[0]:8.4f} {norm_row[1]:8.4f}"
        )
    return lines


def append_epoch_log(
    log_path: Path,
    epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
) -> None:
    lines = [f"Epoch {epoch}"]
    lines.extend(_format_confusion_block("train", train_metrics))
    lines.extend(_format_confusion_block("val", val_metrics))
    lines.append("")

    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_loss_curve(history: list[dict[str, float]], output_path: Path) -> None:
    if not history:
        return

    epochs = [int(item["epoch"]) for item in history]
    train_step_losses = [float(item.get("train_step_loss", item["train_loss"])) for item in history]
    train_losses = [float(item["train_loss"]) for item in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_step_losses, label="train_step_loss", linewidth=2)
    plt.plot(epochs, train_losses, label="train_loss_eval", linewidth=1.5, linestyle="--", alpha=0.8)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("NN Train Loss Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits, split_summary = build_train_val_splits(
        dataset_dir=args.dataset_dir,
        train_min_sample_id=args.train_min_sample_id,
        train_max_sample_id=args.train_max_sample_id,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    for split_name, (_, split_y) in splits.items():
        neg_count = int(np.sum(split_y == 0))
        pos_count = int(np.sum(split_y == 1))
        print(f"{split_name}: total={len(split_y)}, label0={neg_count}, label1={pos_count}")

    loaders, mean, std = create_dataloaders(
        splits=splits,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Binary3DCNN().to(device)

    train_labels = splits["train"][1]
    pos_count = max(1, int(train_labels.sum()))
    neg_count = max(1, int(len(train_labels) - pos_count))
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    log_path = args.output_dir / "nn_train.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("3D CNN training log (nn_train)\n\n")
        f.write(f"train_sample_id_range: [{args.train_min_sample_id}, {args.train_max_sample_id}]\n")
        f.write(f"val_ratio: {args.val_ratio}\n")
        f.write(f"threshold: {args.threshold}\n")
        f.write(json.dumps(split_summary, ensure_ascii=False, indent=2))
        f.write("\n\n")

    history: list[dict[str, float]] = []
    last_val_metrics: dict[str, float] | None = None

    for epoch in range(1, args.epochs + 1):
        train_step_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        train_metrics = evaluate_split(model, loaders["train"], criterion, device, args.threshold)
        val_metrics = evaluate_split(model, loaders["val"], criterion, device, args.threshold)
        last_val_metrics = val_metrics

        epoch_record = {
            "epoch": epoch,
            "train_step_loss": train_step_loss,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:03d} | "
            f"train_step_loss={train_step_loss:.4f} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"train_f1={train_metrics['f1']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"val_auc={val_metrics['roc_auc']:.4f}"
        )

        if args.log_every > 0 and epoch % args.log_every == 0:
            append_epoch_log(log_path, epoch, train_metrics, val_metrics)

    if not history or last_val_metrics is None:
        raise RuntimeError("Training did not produce a valid model state.")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "mean": mean,
        "std": std,
        "threshold": args.threshold,
        "num_classes": 2,
        "selection_metric": "last_epoch",
        "last_val_f1": last_val_metrics["f1"],
        "last_val_auc": last_val_metrics["roc_auc"],
        "split_summary": split_summary,
        "args": vars(args),
    }
    torch.save(checkpoint, args.output_dir / "final_model.pt")

    with open(args.output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    save_loss_curve(history, args.output_dir / "loss_curve.png")
    print(
        f"\nSaved last epoch (epoch {args.epochs}) | "
        f"val F1={last_val_metrics['f1']:.4f} | "
        f"val AUC={last_val_metrics['roc_auc']:.4f} | "
        f"threshold={args.threshold:.2f}"
    )
    print(f"Saved model to {args.output_dir / 'final_model.pt'}")


if __name__ == "__main__":
    main()
