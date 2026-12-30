"""Shared paths, input tensors and the fixed training split."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/metal_nut"
OUT = ROOT / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_image(path, size=256):
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.array(rgb))
    return pixels.permute(2, 0, 1).float() / 255


def split_data():
    paths = sorted((DATA / "train/good").glob("*.png"))
    if len(paths) < 5:
        raise ValueError("Expected normal PNG images in data/metal_nut/train/good")
    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(paths), generator=generator).tolist()
    shuffled = [paths[i] for i in indices]
    split = len(paths) // 5
    return shuffled[split:], shuffled[:split]
