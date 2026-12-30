"""Train only on normal nuts. Run with .venv/Scripts/python.exe train.py."""
import csv
import argparse
from data_utils import DEVICE, OUT, split_data, load_image
import torch
from torch.utils.data import DataLoader
from autoencoder import Autoencoder
from v2 import AutoencoderV2, reconstruction_loss


def run_epoch(model, loader, loss_function, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0
    with torch.set_grad_enabled(training):
        for x in loader:
            x = x.to(DEVICE)
            if training:
                optimizer.zero_grad()
            reconstruction = model(x)
            loss = loss_function(x, reconstruction)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.detach() * len(x)
    return total.item() / len(loader.dataset)


def train(version):
    torch.manual_seed(42)
    if version == "v2":
        folder = OUT / "v2"
        model = AutoencoderV2()
        loss_function = reconstruction_loss
    else:
        folder = OUT
        model = Autoencoder()
        loss_function = torch.nn.functional.mse_loss
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    training, val = split_data()
    print(DEVICE, len(training), "train,", len(val), "validation")
    # Cache resized tensors in RAM to avoid decoding PNGs every epoch.
    training_images = [load_image(p) for p in training]
    validation_images = [load_image(p) for p in val]
    train_loader = DataLoader(training_images, batch_size=16, shuffle=True)
    val_loader = DataLoader(validation_images, batch_size=16)
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    best = float("inf")
    snapshots = {}
    with (folder / "loss.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "validation_loss"])
        for epoch in range(1, 51):
            tr = run_epoch(model, train_loader, loss_function, optimizer)
            va = run_epoch(model, val_loader, loss_function)
            scheduler.step()
            writer.writerow([epoch, tr, va])
            f.flush()
            print(epoch, round(tr, 7), round(va, 7))
            if va < best:
                best = va
                checkpoint = {
                    "weights": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": va,
                    "validation": [p.name for p in val],
                }
                if version == "v1":
                    checkpoint["mse"] = va
                torch.save(checkpoint, folder / "best.pt")
            if epoch in (1, 5, 20, 50):
                with torch.no_grad():
                    examples = torch.stack(validation_images[:3]).to(DEVICE)
                    snapshots[epoch] = model(examples).cpu()
                torch.save(snapshots, folder / "progress.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    train(parser.parse_args().version)
