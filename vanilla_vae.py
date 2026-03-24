#%%
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image, make_grid
from datasetBuild import diseaseDataset
#%% VAE  ##-> VQVAE
class VAE(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU()
        )

        self.fc_mu = nn.Conv2d(256, latent_dim, 3, padding=1)
        self.fc_logvar = nn.Conv2d(256, latent_dim, 3, padding=1)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, 1, 1),
            nn.Tanh()
        )

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar

#%% Train VAE
def train_vae():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = diseaseDataset("./data")
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    vae_model = VAE(latent_dim=64).to(device)
    optimizer = torch.optim.Adam(vae_model.parameters(), lr=1e-4)

    for epoch in range(20):
        for x, _ in loader:
            x = x.to(device)
            recon, mu, logvar = vae_model(x)

            recon_loss = F.mse_loss(recon, x)
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + 1e-4 * kl_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch} - Total: {loss.item():.4f} | Recon: {recon_loss.item():.4f} | KL: {kl_loss.item():.4f}")

    torch.save(vae_model.state_dict(), "vae.pth")
    print("VAE model saved!")

#%%
train_vae()
device = "cuda" if torch.cuda.is_available() else "cpu"
save_dir = "./outputVAE2"
os.makedirs(save_dir, exist_ok=True)

vae_model = VAE(latent_dim=64).to(device)
vae_model.load_state_dict(torch.load("vae.pth", map_location=device))
vae_model.eval()

dataset = diseaseDataset("./data")
loader = DataLoader(dataset, batch_size=12, shuffle=True)

with torch.no_grad():
    x, labels = next(iter(loader))
    x = x.to(device)

    # reconstruct image
    x_recon, mu, logvar = vae_model(x)

    # original vs reconstruct
    comparison = torch.cat([x[:6], x_recon[:6]], dim=0)  # 上半原圖，下半重建
    grid = make_grid(comparison * 0.5 + 0.5, nrow=6)
    save_image(grid, save_dir + "/vae_reconstruction.png")
    print("Saved VAE reconstruction to outputVAE/vae_reconstruction.png")

    # from latent space sample stoochastically（純 VAE 生成）
    z_random = torch.randn(12, 64, 32, 32).to(device) 
    x_gen = vae_model.decode(z_random)
    grid_gen = make_grid(x_gen * 0.5 + 0.5, nrow=6)
    save_image(grid_gen, save_dir + "/vae_random_sample.png")
    print("Saved VAE random sample to outputVAE/vae_random_sample.png")
