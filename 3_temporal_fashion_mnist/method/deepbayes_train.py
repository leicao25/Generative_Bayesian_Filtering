"""
DeepBayes GBZ (model F) .

GBZ-F trains a conditional VAE with an auxiliary p(y|z) head:
  Encoder  : q(z | x, y)  -- CNN on x, conditioned on one-hot y
  Decoder  : p(x | z)     -- deconvolutional generator
  Classifier head: p(y | z) -- MLP on z → logit_y

Training ELBO:
  L = E_q[ log p(x|z) + log p(y|z) ] - KL(q(z|x,y) || p(z))

"""
import os

import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cvae_train import TemporalMNISTDataset, one_hot


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GBZ(nn.Module):
    """
    GBZ model F (fully supervised variant).

    Encoder q(z|x,y):  CNN(x) → features, then FC([features, y]) → (mu, logvar)
    Decoder p(x|z):    FC + deconv → x_recon  (same arch as CVAE decoder)
    p(y|z) head:       FC(z) → logit_y
    """
    def __init__(self, class_size=4, latent_size=64, dim_h=256,
                 img_channels=1, img_size=28):
        super().__init__()
        self.class_size  = class_size
        self.latent_size = latent_size
        self.img_channels = img_channels
        self.img_size = img_size

        # --- Encoder CNN (shared feature extractor, no y conditioning yet) ---
        self.enc_conv1 = nn.Conv2d(img_channels, 32, 4, stride=2, padding=1)  # 14x14
        self.enc_bn1   = nn.BatchNorm2d(32)
        self.enc_conv2 = nn.Conv2d(32, 64, 4, stride=2, padding=1)            # 7x7
        self.enc_bn2   = nn.BatchNorm2d(64)
        self.enc_conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)           # 4x4
        self.enc_bn3   = nn.BatchNorm2d(128)
        self.enc_flatten   = nn.Flatten()
        self.enc_fc_fea    = nn.Linear(128 * 4 * 4, dim_h)

        # --- Encoder MLP: [features, y] → (mu, logvar) ---
        self.enc_fc_mu     = nn.Linear(dim_h + class_size, latent_size)
        self.enc_fc_logvar = nn.Linear(dim_h + class_size, latent_size)

        # --- Decoder p(x|z) ---
        self.dec_fc       = nn.Linear(latent_size, 128 * 4 * 4)
        self.dec_unflatten = nn.Unflatten(1, (128, 4, 4))
        self.dec_deconv1  = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)  # 8x8
        self.dec_deconv2  = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)   # 16x16
        self.dec_deconv3  = nn.ConvTranspose2d(32, img_channels, 4, stride=2, padding=1)  # 32x32

        # --- p(y|z) head ---
        self.pyz_fc1  = nn.Linear(latent_size, dim_h)
        self.pyz_fc2  = nn.Linear(dim_h, class_size)

        self.elu = nn.ELU()

    def encode(self, x, c):
        """x: (N,1,28,28)  c: (N, class_size) one-hot"""
        h = self.elu(self.enc_bn1(self.enc_conv1(x)))
        h = self.elu(self.enc_bn2(self.enc_conv2(h)))
        h = self.elu(self.enc_bn3(self.enc_conv3(h)))
        fea = self.elu(self.enc_fc_fea(self.enc_flatten(h)))
        fea_c = torch.cat([fea, c], dim=1)
        return self.enc_fc_mu(fea_c), self.enc_fc_logvar(fea_c)

    def decode(self, z):
        """z: (N, latent_size) → (N,1,28,28)"""
        h = self.elu(self.dec_fc(z))
        h = self.dec_unflatten(h)
        h = self.elu(self.dec_deconv1(h))
        h = self.elu(self.dec_deconv2(h))
        h = self.dec_deconv3(h)
        h = h[:, :, 2:30, 2:30]  # crop 32→28
        return torch.sigmoid(h)

    def pyz(self, z):
        """z → logit_y  (N, class_size)"""
        h = self.elu(self.pyz_fc1(z))
        return self.pyz_fc2(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        logit_y = self.pyz(z)
        return recon_x, logit_y, mu, logvar


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def loss_function(recon_x, x, logit_y, y_idx, mu, logvar, beta=1.0):
    """
    -ELBO = MSE(recon, x) + CE(logit_y, y) + beta * KL
    """
    mse = F.mse_loss(recon_x.view(-1, 784), x.view(-1, 784), reduction='sum')
    ce  = F.cross_entropy(logit_y, y_idx, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + ce + beta * kld


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size   = 1024 * 4
    latent_size  = 64
    dim_h        = 256
    class_size   = 5
    beta         = 1.0
    epochs       = 1000
    lr           = 1e-3

    train_loader = DataLoader(
        TemporalMNISTDataset("data/temporal_mnist_train.pt"),
        batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True,
    )

    os.makedirs("models",  exist_ok=True)
    os.makedirs("results", exist_ok=True)

    model = GBZ(class_size=class_size, latent_size=latent_size, dim_h=dim_h).to(device)
    print(f"Device: {device} | class_size={class_size} | latent_size={latent_size} | beta={beta} | epochs={epochs}")
    print(f"Train samples: {len(train_loader.dataset)}")

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=8, min_lr=1e-6,
    )

    metrics_path = os.path.join("results", "deepbayes_train_metrics.txt")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            c = one_hot(labels, class_size)
            optimizer.zero_grad()
            recon_x, logit_y, mu, logvar = model(data, c)
            loss = loss_function(recon_x, data, logit_y, labels, mu, logvar, beta)
            loss.backward()
            total_loss += loss.detach().item()
            optimizer.step()

        avg_loss = total_loss / len(train_loader.dataset)
        scheduler.step(avg_loss)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:03d} | loss={avg_loss:.4f} | lr={current_lr:.6f}")

        with open(metrics_path, 'a') as f:
            f.write(f"Epoch {epoch:03d} loss={avg_loss:.4f} lr={current_lr:.6f}\n")

    torch.save(model.state_dict(), os.path.join("models", f"deepbayes_epoch{epochs}.pt"))
    print(f"\nDone. Model saved to models/deepbayes_epoch{epochs}.pt")


if __name__ == "__main__":
    main()
