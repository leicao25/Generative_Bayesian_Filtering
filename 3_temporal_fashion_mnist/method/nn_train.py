"""Train CNN classifier."""

import os

import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cvae_train import TemporalMNISTDataset


class CNNClassifier(nn.Module):
    """Simple two-layer CNN classifier."""
    def __init__(self, class_size=4, img_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(img_channels, 16, 3, stride=2, padding=1)   # 14x14
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)             # 7x7
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 7 * 7, class_size)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        return self.fc(self.flatten(h))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 1024 * 8
    class_size = 5
    epochs = 1000
    lr = 5e-4

    train_loader = DataLoader(
        TemporalMNISTDataset("data/temporal_mnist_train.pt"),
        batch_size=batch_size, shuffle=True, num_workers=1, pin_memory=True,
    )

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    model = CNNClassifier(class_size=class_size).to(device)
    print(f"Device: {device}  |  class_size={class_size}  |  epochs={epochs}")
    print(f"Train samples: {len(train_loader.dataset)}")

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6,
    )

    metrics_path = os.path.join("results", "nn_metrics.txt")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(data)
            loss = F.cross_entropy(logits, labels, reduction='sum')
            loss.backward()
            train_loss += loss.detach().item()
            optimizer.step()

        train_loss /= len(train_loader.dataset)
        scheduler.step(train_loss)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | lr={current_lr:.6f}")

        with open(metrics_path, 'a') as f:
            f.write(f"Epoch {epoch:03d} train_loss={train_loss:.4f} lr={current_lr:.6f}\n")

    torch.save(model.state_dict(), os.path.join("models", f"nn_epoch{epochs}.pt"))
    print(f"\nTraining complete. Model saved to models/nn_epoch{epochs}.pt")


if __name__ == "__main__":
    main()
