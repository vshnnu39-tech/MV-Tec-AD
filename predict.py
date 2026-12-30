"""Give a photo path on the command line, or run without one for a file picker."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent / ".mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from data_utils import load_image
from patches import BANK_FILE, load_network, predict_batch
from data_utils import DEVICE, OUT


@torch.inference_mode()
def inspect_nut(path):
    torch.set_num_threads(4)
    saved = torch.load(BANK_FILE, map_location="cpu", weights_only=True)
    bank = saved["bank"].to(DEVICE)
    threshold = saved["threshold"]
    network = load_network()
    scores, maps = predict_batch(network, bank, [path])
    score = scores.item()
    verdict = "DEFECT SUSPECTED" if score > threshold else "PASS"
    print(f"{verdict}   score {score:.4f}   threshold {threshold:.4f}")

    image = load_image(path).permute(1, 2, 0)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), layout="constrained")
    fig.suptitle(f"{verdict}    |    Score {score:.3f}    |    Threshold {threshold:.3f}",
                 size=15, weight="bold")
    axes[0].imshow(image)
    axes[0].set_title("Input")
    heat = axes[1].imshow(maps[0], cmap="inferno", vmin=0, vmax=max(score, threshold))
    axes[1].set_title("Nearest patch distance")
    fig.colorbar(heat, ax=axes[1], shrink=0.7)
    axes[2].imshow(image)
    strength = (maps[0] / threshold).clamp(0, 1).numpy()
    axes[2].imshow(strength, cmap="inferno", alpha=strength**3 * 0.85, vmin=0, vmax=1)
    axes[2].set_title("Areas to inspect")
    for ax in axes:
        ax.axis("off")
    folder = OUT / "inspections"
    folder.mkdir(exist_ok=True)
    output = folder / (path.parent.name + "_" + path.stem + ".png")
    if output.resolve() == path.resolve():
        output = output.with_name("review_" + output.name)
    fig.savefig(output, dpi=135)
    plt.close(fig)
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", type=Path)
    args = parser.parse_args()
    if args.image:
        inspect_nut(args.image)
    else:
        from tkinter import filedialog
        selection = filedialog.askopenfilename(title="Select a metal nut photo")
        if selection:
            result = inspect_nut(Path(selection))
            import webbrowser
            webbrowser.open(result.as_uri())
