"""Plot training progress and evaluate a fixed reconstruction-error baseline."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix
import torch
from data_utils import DATA, OUT, DEVICE, load_image
from autoencoder import Autoencoder


def grid(columns, names, file):
    fig, axes = plt.subplots(len(names), len(columns), figsize=(2.4*len(columns), 2.4*len(names)), layout="constrained")
    for j, (title, images) in enumerate(columns.items()):
        axes[0,j].set_title(title)
        for i, img in enumerate(images):
            ax = axes[i,j]
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(names[i])
            if img.ndim == 3:
                ax.imshow(img.permute(1,2,0))
            else:
                ax.imshow(img, cmap="inferno", vmin=0, vmax=0.04)
    fig.savefig(OUT / file, dpi=110)
    plt.close(fig)


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(4)
    ck = torch.load(OUT / "best.pt", map_location="cpu", weights_only=True)
    model = Autoencoder()
    model.load_state_dict(ck["weights"])
    model.to(DEVICE).eval()
    val = torch.stack([load_image(DATA / "train/good" / p) for p in ck["validation"]])
    snapshots = torch.load(OUT / "progress.pt", weights_only=True)
    grid({"Input": val[:3], **{f"Epoch {k}": v for k,v in snapshots.items()}},
         ck["validation"][:3], "progress.png")
    e, tr, va = np.loadtxt(OUT / "loss.csv", delimiter=",", skiprows=1).T
    plt.figure(figsize=(7,4), layout="constrained")
    plt.semilogy(e,tr,label="Training")
    plt.semilogy(e,va,label="Validation")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Mean squared error (log scale)")
    plt.savefig(OUT / "loss.png")
    plt.close()

    def reconstruct(x):
        y = torch.cat([model(b.to(DEVICE)).cpu() for b in x.split(16)])
        error = (x-y).square().mean(1)
        return y, error, error.mean((1,2)).numpy()

    _, _, scores = reconstruct(val)
    assert np.isclose(scores.mean(), ck["mse"], rtol=1e-4)
    threshold = np.quantile(scores, 0.95)
    paths = sorted((DATA / "test").glob("*/*.png"))
    x = torch.stack([load_image(p) for p in paths])
    y, maps, scores = reconstruct(x)
    classes = np.array([p.parent.name for p in paths])
    labels = classes != "good"
    pred = scores > threshold
    print("Best epoch, validation MSE", ck["epoch"], ck["mse"])
    print("Threshold", threshold, "AUROC", roc_auc_score(labels,scores))
    print("TN FP FN TP", confusion_matrix(labels,pred).ravel())
    with (OUT / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path","mse","predicted_defective"])
        writer.writerows((p.relative_to(DATA), s, int(a)) for p,s,a in zip(paths,scores,pred))
    names = ["good","bent","color","flip","scratch"]
    ids = [np.flatnonzero(classes==c)[0] for c in names]
    for c in names:
        print(c, pred[classes==c].sum(), "flagged of", (classes==c).sum())
    grid({"Input":x[ids], "Reconstruction":y[ids], "Squared error":maps[ids]},
         names, "examples.png")


if __name__ == "__main__":
    evaluate()
