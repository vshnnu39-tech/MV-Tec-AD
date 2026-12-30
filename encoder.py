"""First stage of the metal-nut reconstruction autoencoder."""
from pathlib import Path

from data_utils import load_image
import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Each block halves the height and width.
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(128, 64, 4, stride=2, padding=1), nn.ReLU())
        ])

    def forward(self, x, trace=False):
        for i, block in enumerate(self.blocks, 1):
            x = block(x)
            if trace:
                print(f"Block {i}  {tuple(x.shape)}")
        return x  # Preserve spatial layout for the decoder.


if __name__ == "__main__":
    folder = Path(__file__).parent / "data/metal_nut/train/good"
    paths = sorted(folder.glob("*.png"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(paths)} training images, device = {device}")
    batch = torch.stack([load_image(p) for p in paths[:4]]).to(device)
    print("Input   ", tuple(batch.shape))
    encoder = Encoder().to(device)
    z = encoder(batch, trace=True)
    assert z.shape == (len(batch), 64, 16, 16)
    # Check gradient flow only. No weights are updated.
    z.square().mean().backward()
    for block in encoder.blocks:
        grad = block[0].weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    print("Gradient check passed")
