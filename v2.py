"""V2 keeps the encoder and changes how we reconstruct and measure errors."""
import torch
from torch import nn
import torch.nn.functional as F
from encoder import Encoder


def upsample(inputs, outputs):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(inputs, outputs, kernel_size=3, padding=1),
        nn.ReLU()
    )


class AutoencoderV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = nn.Sequential(
            upsample(64, 128),  # 16 x 16 -> 32 x 32
            upsample(128, 64),
            upsample(64, 32),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.decoder(features)


def local_mean(x):
    # Slide a 7 x 7 window over each colour channel.
    return F.avg_pool2d(x, kernel_size=7, stride=1, padding=3, count_include_pad=False)


def error_map(x, y):
    # SSIM compares local brightness, contrast and structure.
    mx = local_mean(x)
    my = local_mean(y)
    vx = local_mean(x*x) - mx*mx
    vy = local_mean(y*y) - my*my
    covariance = local_mean(x*y) - mx*my

    # Small constants keep nearly uniform windows stable for pixels in [0, 1].
    brightness = (2*mx*my + 0.01**2) / (mx**2 + my**2 + 0.01**2)
    structure = (2*covariance + 0.03**2) / (vx + vy + 0.03**2)
    ssim = (brightness * structure).clamp(-1, 1)
    squared_error = (x - y)**2
    combined = 0.5 * squared_error + 0.5 * (1 - ssim) / 2
    return combined.mean(dim=1)  # Average RGB channels, keep each pixel.


def reconstruction_loss(x, y):
    return error_map(x, y).mean()


def local_score(maps):
    # Average the worst 1% of pixels after smoothing out isolated spikes.
    smooth = local_mean(maps.unsqueeze(1))
    pixels = smooth.flatten(start_dim=1)
    count = max(1, pixels.shape[1] // 100)
    return pixels.topk(count).values.mean(dim=1)
