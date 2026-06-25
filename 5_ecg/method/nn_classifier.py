"""
Evaluate a trained CNN1DClassifier on the MIT-BIH test split.

Outputs
-------
  - Per-class precision / recall / F1  (complement to utils metrics)
  - Accuracy, Brier score, ECE, Coverage  (via utils.compute_and_print_metrics)
  - dataset/confusion_matrix.png   (counts  +  row-normalised side-by-side)
  - results/nn_classification_result.txt  (one appended line per run)
"""

import argparse
import os
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nn_train import CNN1DClassifier, MITBIHDataset, CLASS_NAMES, NUM_CLASSES
from utils import compute_and_print_metrics, add_gaussian_noise

DEFAULT_MODEL = os.path.join("models", "ecg_nn_epoch500.pt")


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_path: str, device: torch.device) -> CNN1DClassifier:
    model = CNN1DClassifier(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(
    model: CNN1DClassifier,
    loader: DataLoader,
    device: torch.device,
    noise_std: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, Counter]:
    """
    Run model on the test loader and return:
      probs            FloatTensor [N, NUM_CLASSES]
      labels           LongTensor  [N]
      misclass_counter Counter {(true, pred): count}  for misclassified samples
    """
    all_probs:  list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    misclass_counter: Counter = Counter()

    with torch.no_grad():
        for beats, labels in loader:
            beats = beats.to(device)
            if noise_std > 0.0:
                beats = add_gaussian_noise(beats, noise_std)
            probs = F.softmax(model(beats), dim=1).cpu()
            preds = probs.argmax(dim=1)
            all_probs.append(probs)
            all_labels.append(labels)
            for true, pred in zip(labels.tolist(), preds.tolist()):
                if true != pred:
                    misclass_counter[(true, pred)] += 1

    return torch.cat(all_probs, dim=0), torch.cat(all_labels, dim=0), misclass_counter


# ── Per-class F1 (supplement to utils metrics) ───────────────────────────────

def print_per_class_f1(probs: torch.Tensor, labels: torch.Tensor) -> dict:
    """Compute and print per-class precision / recall / F1.
    Returns dict[class_name -> {precision, recall, f1, support}].
    """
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
        per_class[name] = dict(
            precision=precision, recall=recall, f1=f1,
            support=int((labs == i).sum()),
        )

    macro_f1    = float(np.mean([v["f1"]      for v in per_class.values()]))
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

def build_confusion_matrix(probs: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    preds = probs.argmax(dim=1).numpy()
    labs  = labels.numpy()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(labs, preds):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm: np.ndarray, save_path: str) -> None:
    """Side-by-side: raw counts  |  row-normalised (= per-class recall)."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("CNN1D  |  Confusion Matrix — MIT-BIH AAMI (test split)",
                 fontsize=13, fontweight="bold")

    panels = [
        (cm,      ".0f", "Counts"),
        (cm_norm, ".2%", "Row-normalised  (Recall per class)"),
    ]
    for ax, (data, fmt, title) in zip(axes, panels):
        vmax = data.max() if data.max() > 0 else 1
        im = ax.imshow(data, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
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
        description="Evaluate CNN1DClassifier on MIT-BIH test set"
    )
    parser.add_argument("--model",      type=str,   default=DEFAULT_MODEL)
    parser.add_argument("--data",       type=str,   default="dataset/mitbih_test.npz")
    parser.add_argument("--batch-size", type=int,   default=1024)
    parser.add_argument("--noise-std",  type=float, default=0.4,
                        help="Std of Gaussian noise added to z-score normalised beats "
                             "(0 = no noise).  E.g. 0.1 ≈ 10%% of 1σ amplitude.")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    print(f"Model      : {args.model}")
    print(f"Data       : {args.data}")
    if args.noise_std > 0:
        print(f"Noise std  : {args.noise_std}")

    model       = load_model(args.model, device)
    test_ds     = MITBIHDataset(args.data)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )
    print(f"Test beats : {len(test_ds):,}")

    probs, labels, misclass_counter = run_inference(
        model, test_loader, device, noise_std=args.noise_std
    )

    # ── Standard metrics (accuracy / Brier / ECE / Coverage) via utils ───────
    print("\n── Standard metrics ─────────────────────────────────────────")
    m = compute_and_print_metrics(probs, labels, misclass_counter)

    # ── Per-class precision / recall / F1 (utils does not provide these) ─────
    print("\n── Per-class metrics ────────────────────────────────────────")
    per_class, macro_f1, weighted_f1 = print_per_class_f1(probs, labels)

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = build_confusion_matrix(probs, labels)
    plot_confusion_matrix(cm, os.path.join("results", "nn_confusion_matrix.png"))

    # ── Persist summary ───────────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    result_path = os.path.join("results", "nn_classification_result.txt")
    with open(result_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name}  noise_std={args.noise_std:.3f}  "
            f"accuracy={m['accuracy']:.4f}  "
            f"macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}  "
            f"brier={m['brier']:.4f}  ece={m['ece']:.4f}  "
            f"coverage_75={m.get('coverage_75', float('nan')):.4f}\n"
        )
    print(f"\nResult appended → {result_path}")


if __name__ == "__main__":
    main()
