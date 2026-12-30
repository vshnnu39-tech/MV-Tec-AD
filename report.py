"""View the same five examples across all models and inspect classification errors."""
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent / ".mplcache"))
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from compare import load_mask
from data_utils import DATA, OUT, DEVICE, load_image
from patches import BANK_FILE, load_network, predict_batch


def show_grid(paths, columns, labels, title, filename):
    fig, axes = plt.subplots(len(paths), len(columns)+2, squeeze=False, figsize=(2.1*(len(columns)+2), 2*len(paths)+0.6))
    fig.suptitle(title, fontsize=15, weight="bold", y=0.99)
    for i, path in enumerate(paths):
        axes[i, 0].imshow(load_image(path).permute(1, 2, 0))
        axes[i, 0].set_ylabel(labels[i], fontsize=10)
        axes[i, 1].imshow(load_mask(path), cmap="gray", vmin=0, vmax=1)
        for j, maps in enumerate(columns.values(), start=2):
            # A single scale per model across all examples in this figure.
            axes[i, j].imshow(maps[i], cmap="inferno", vmin=0, vmax=maps.max())
    for ax, name in zip(axes[0], ["Input", "True mask"] + list(columns)):
        ax.set_title(name)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, 1, 0.96), pad=0.45)
    fig.savefig(OUT / filename, dpi=125)
    plt.close(fig)


@torch.inference_mode()
def report():
    names = ["good", "bent", "color", "flip", "scratch"]
    paths = [DATA / "test" / name / "000.png" for name in names]
    columns = {
        "V1 squared error": np.load(OUT / "v1_examples.npy"),
        "V2 local error": np.load(OUT / "v2_examples.npy"),
        "Patch distance": np.load(OUT / "patch_examples.npy")
    }
    show_grid(paths, columns, names, "Where does each model see a defect?", "comparison.png")

    mistakes = []
    labels = []
    with (OUT / "all_predictions.csv").open() as f:
        for row in csv.DictReader(f):
            if row["method"] == "patch" and row["predicted_defect"] != row["actual_defect"]:
                path = DATA / row["path"]
                mistakes.append(path)
                labels.append(f"{path.parent.name} {path.stem}\n{float(row['score']):.3f}")
    if mistakes:
        saved = torch.load(BANK_FILE, map_location="cpu", weights_only=True)
        _, maps = predict_batch(load_network(), saved["bank"].to(DEVICE), mistakes)
        title = f"Patch detector errors   |   threshold {saved['threshold']:.3f}"
        show_grid(mistakes, {"Patch distance": maps.numpy()}, labels, title, "mistakes.png")


if __name__ == "__main__":
    report()
