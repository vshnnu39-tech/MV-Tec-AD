"""Reconstruct 256 x 256 RGB metal-nut images from spatial features."""
from pathlib import Path

import torch
from torch import nn

from encoder import Encoder
from data_utils import load_image


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Each block doubles the spatial dimensions.
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(64, 128, 4, stride=2, padding=1), nn.ReLU()),
            nn.Sequential(nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU()),
            nn.Sequential(nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU()),
            nn.Sequential(nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid())
        ])

    def forward(self, z, trace=False):
        for i, block in enumerate(self.blocks, 1):
            z = block(z)
            if trace:
                print(f"Decoder {i}  {tuple(z.shape)}")
        return z


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x, trace=False):
        z = self.encoder(x, trace=trace)
        return self.decoder(z, trace=trace)


if __name__ == "__main__":
    folder = Path(__file__).parent / "data/metal_nut/train/good"
    paths = sorted(folder.glob("*.png"))[:4]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.stack([load_image(p) for p in paths]).to(device)
    model = Autoencoder().to(device)
    print(device, "input", tuple(x.shape))
    reconstruction = model(x, trace=True)
    assert reconstruction.shape == x.shape
    assert reconstruction.min() >= 0 and reconstruction.max() <= 1

    # The original image is the target. Check gradients without updating weights.
    loss = nn.MSELoss()(reconstruction, x)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, name
    print("Output shape, pixel range and gradients passed")
