"""Train conditional VAE."""

import os

import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image


class TemporalMNISTDataset(Dataset):
    def __init__(self, path: str):
        data = torch.load(path)
        images = data["images"]  # (N, 500, 28, 28)
        labels = data["labels"]  # (N, 500)
        N, T, H, W = images.shape
        self.images = images.view(N * T, 1, H, W)
        self.labels = labels.view(N * T)

    def __len__(self):
        return self.images.size(0)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def one_hot(labels, class_size):
    return F.one_hot(labels, class_size).float()


class CVAE(nn.Module):
    def __init__(self, feature_size, latent_size, class_size, img_channels=1, img_size=28):
        super(CVAE, self).__init__()
        self.feature_size = feature_size
        self.class_size = class_size
        self.latent_size = latent_size
        self.img_channels = img_channels
        self.img_size = img_size

        # Encoder: condition input by concatenating a class channel
        self.enc_conv1 = nn.Conv2d(img_channels + class_size, 64, 4, stride=2, padding=1)  # 14x14
        self.enc_bn1 = nn.BatchNorm2d(64)
        self.dropout1 = nn.Dropout(0.1)
        self.enc_conv2 = nn.Conv2d(64, 128, 4, stride=2, padding=1)  # 7x7
        self.enc_bn2 = nn.BatchNorm2d(128)
        self.dropout2 = nn.Dropout(0.1)
        self.enc_conv3 = nn.Conv2d(128, 256, 3, stride=2, padding=1)  # 4x4
        self.enc_bn3 = nn.BatchNorm2d(256)
        self.dropout3 = nn.Dropout(0.1)
        self.enc_flatten = nn.Flatten()
        self.enc_fc1 = nn.Linear(256 * 4 * 4, 512)
        self.enc_fc2 = nn.Linear(512, 256)
        self.enc_fc_mu = nn.Linear(256, latent_size)
        self.enc_fc_logvar = nn.Linear(256, latent_size)

        # Decoder: bring in class info by concatenating with latent
        self.dec_fc1 = nn.Linear(latent_size + class_size, 512)
        self.dec_fc2 = nn.Linear(512, 256 * 4 * 4)
        self.dec_unflatten = nn.Unflatten(dim=1, unflattened_size=(256, 4, 4))
        self.dec_deconv1 = nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1)  # 8x8
        self.dec_deconv2 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)   # 16x16
        self.dec_deconv3 = nn.ConvTranspose2d(64, img_channels, 4, stride=2, padding=1)  # 32x32, crop to 28x28
        self.sigmoid = nn.Sigmoid()
        self.elu = nn.ELU()

    def encode(self, x, c):
        '''
        x: (bs, 1, 28, 28)
        c: (bs, class_size)
        '''
        bs = x.size(0)
        # Expand c to be concat as channels
        c_img = c[:, :, None, None].expand(bs, self.class_size, self.img_size, self.img_size)
        x = torch.cat([x, c_img], dim=1) # (bs, 1 + class_size, 28, 28)
        h = self.dropout1(self.elu(self.enc_bn1(self.enc_conv1(x))))  # -> (bs, 32, 14, 14)
        h = self.dropout2(self.elu(self.enc_bn2(self.enc_conv2(h))))  # -> (bs, 64, 7, 7)
        h = self.dropout3(self.elu(self.enc_bn3(self.enc_conv3(h))))  # -> (bs, 128, 4, 4)
        h = self.enc_flatten(h)          # -> (bs, 256*4*4)
        h = self.elu(self.enc_fc1(h))
        h = self.elu(self.enc_fc2(h))
        mu = self.enc_fc_mu(h)
        logvar = self.enc_fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def decode(self, z, c):
        '''
        z: (bs, latent_size)
        c: (bs, class_size)
        '''
        zc = torch.cat([z, c], dim=1)
        h = self.elu(self.dec_fc1(zc))           # (bs, 512)
        h = self.elu(self.dec_fc2(h))            # (bs, 256*4*4)
        h = self.dec_unflatten(h)                # (bs, 256, 4, 4)
        h = self.elu(self.dec_deconv1(h))  # (bs, 128, 8, 8)
        h = self.elu(self.dec_deconv2(h))  # (bs, 64, 16, 16)
        h = self.dec_deconv3(h)                  # (bs, 1, 32, 32)
        # Crop to 28x28 output (matching input)
        h = h[:, :, 2:30, 2:30]                  # (bs, 1, 28, 28)
        return self.sigmoid(h)

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, c)
        return recon_x, mu, logvar


# Reconstruction + KL divergence losses summed over all elements and batch
def loss_function(recon_x, x, mu, logvar, beta=1.0):
    # MSE reconstruction on flattened pixels (sum over batch and dimensions)
    MSE = F.mse_loss(recon_x.view(-1, 784), x.view(-1, 784), reduction="sum")
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + beta * KLD


def eval_loss(model, loader, device, beta):
    """Compute average ELBO loss on a data loader (no side effects)."""
    total_loss = 0
    with torch.no_grad():
        for data, labels in loader:
            data, labels = data.to(device), labels.to(device)
            labels = one_hot(labels, model.class_size)
            recon_batch, mu, logvar = model(data, labels)
            total_loss += loss_function(recon_batch, data, mu, logvar, beta).item()
    return total_loss / len(loader.dataset)


def save_reconstruction(model, loader, device, epoch):
    """Save reconstruction comparison from the first batch of loader."""
    with torch.no_grad():
        data, labels = next(iter(loader))
        data, labels = data.to(device), labels.to(device)
        labels = one_hot(labels, model.class_size)
        recon_batch, _, _ = model(data, labels)
        n = min(data.size(0), 5)
        comparison = torch.cat([data[:n], recon_batch.view(-1, 1, 28, 28)[:n]])
        save_image(comparison.cpu(),
                   f'figures/reconstruction_{epoch:04d}.png', nrow=n)


def main():
    device = torch.device("cuda")

    batch_size = 1024 * 8
    latent_size = 16
    class_size = 4
    beta = 0.9
    epochs = 1000
    val_ratio = 0.1
    samples_per_class = 4  # number of samples generated per class digit

    full_train = TemporalMNISTDataset("data/temporal_mnist_train.pt")
    n_val = int(len(full_train) * val_ratio)
    n_train = len(full_train) - n_val
    train_set, val_set = torch.utils.data.random_split(
        full_train, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=1, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=1, pin_memory=True)
    test_loader  = DataLoader(
        TemporalMNISTDataset("data/temporal_mnist_test.pt"),
        batch_size=batch_size, shuffle=False, num_workers=1, pin_memory=True,
    )

    os.makedirs('models', exist_ok=True)
    os.makedirs('figures', exist_ok=True)

    model = CVAE(28*28, latent_size, class_size).to(device)
    print(f"beta={beta}, latent_size={latent_size}, val_ratio={val_ratio}, epochs={epochs}")
    print(f"train={n_train}, val={n_val}")

    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    metrics_path = os.path.join('figures', 'metrics_raw.txt')
    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            labels = one_hot(labels, class_size)
            recon_batch, mu, logvar = model(data, labels)
            optimizer.zero_grad()
            loss = loss_function(recon_batch, data, mu, logvar, beta)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()
        train_loss /= n_train

        model.eval()
        val_loss = eval_loss(model, val_loader, device, beta)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        print(f'Epoch {epoch:4d} | train {train_loss:.4f} | val {val_loss:.4f} | lr {current_lr:.6f}')
        with open(metrics_path, 'a') as f:
            f.write(f"Epoch {epoch:04d} train: {train_loss:.4f} val: {val_loss:.4f} LR: {current_lr:.6f}\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join('models', 'cvae_best.pt'))

        if epoch % 50 == 0:
            save_reconstruction(model, test_loader, device, epoch)
            with torch.no_grad():
                # samples_per_class samples for each of class_size digits
                c = torch.eye(class_size, class_size).to(device).repeat_interleave(samples_per_class, dim=0)
                z = torch.randn(class_size * samples_per_class, latent_size).to(device)
                sample = model.decode(z, c).cpu()
                save_image(sample.view(class_size * samples_per_class, 1, 28, 28),
                           f'figures/sample_{epoch:04d}.png', nrow=samples_per_class)

    torch.save(model.state_dict(), os.path.join('models', f'cvae_mlp_epoch{epoch}.pt'))
    print(f'Best val loss: {best_val_loss:.4f} — saved to models/cvae_best.pt')

if __name__ == "__main__":
    main()
