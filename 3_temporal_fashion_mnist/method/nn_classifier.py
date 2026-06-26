"""Evaluate trained CNN classifier."""

import argparse
import os
from collections import Counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cvae_train import TemporalMNISTDataset
from nn_train import CNNClassifier
from utils import add_gaussian_noise, compute_and_print_metrics

DEFAULT_MODEL = os.path.join("models", "nn_epoch1000.pt")


def load_model(model_path, class_size, device):
    model = CNNClassifier(class_size=class_size).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def evaluate(model, test_loader, device, noise_std=0.0):
    all_probs, all_labels = [], []
    misclass_counter = Counter()

    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)
            if noise_std > 0.0:
                data = add_gaussian_noise(data, noise_std)
            probs = F.softmax(model(data), dim=1)
            preds = probs.argmax(dim=1)
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
            for true, pred in zip(labels.cpu().numpy(), preds.cpu().numpy()):
                if true != pred:
                    misclass_counter[(int(true), int(pred))] += 1

    all_probs  = torch.cat(all_probs,  dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    metrics = compute_and_print_metrics(all_probs, all_labels, misclass_counter)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate CNN classifier on MNIST test set")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--class-size", type=int, default=5)
    parser.add_argument("--data", type=str, default="data/temporal_mnist_test.pt")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--noise-std", type=float, default=0,
                        help="Std of Gaussian noise added to images, e.g. 0.1")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model: {args.model}")

    model = load_model(args.model, args.class_size, device)

    test_loader = DataLoader(
        TemporalMNISTDataset(args.data),
        batch_size=args.batch_size, shuffle=False, num_workers=1, pin_memory=True,
    )
    print(f"Test samples: {len(test_loader.dataset)}")
    if args.noise_std > 0.0:
        print(f"Gaussian noise std: {args.noise_std:.3f}")

    m = evaluate(model, test_loader, device, noise_std=args.noise_std)

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "nn_classification_result.txt")
    with open(out_path, "a") as f:
        model_name = os.path.basename(args.model)
        f.write(
            f"model={model_name} noise_std={args.noise_std:.3f} "
            f"accuracy={m['accuracy']:.4f} coverage_75={m['coverage_75']:.4f} "
            f"brier={m['brier']:.4f} ece={m['ece']:.4f}\n"
        )
    print(f"Result saved to {out_path}")


if __name__ == "__main__":
    main()
