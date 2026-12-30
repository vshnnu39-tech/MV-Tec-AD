"""Run all models on the same test images. Labels are used only for metrics."""
import csv
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, confusion_matrix
from data_utils import DATA, DEVICE, OUT, split_data
from data_utils import load_image
from autoencoder import Autoencoder
from v2 import AutoencoderV2, error_map, local_score
from patches import BANK_FILE, load_network, predict_batch


def load_mask(path):
    category = path.parent.name
    if category == "good":
        return np.zeros((256, 256), dtype=bool)
    file = DATA / "ground_truth" / category / (path.stem + "_mask.png")
    with Image.open(file) as image:
        mask = image.convert("L").resize((256, 256), Image.Resampling.NEAREST)
    return np.array(mask) > 0


def reconstruct(model, paths, version):
    scores = []
    maps = []
    for start in range(0, len(paths), 8):
        batch = paths[start:start+8]
        x = torch.stack([load_image(p) for p in batch]).to(DEVICE)
        y = model(x)
        if version == "v1":
            errors = (x - y).square().mean(dim=1)
            score = errors.mean(dim=(1, 2))
        else:
            errors = error_map(x, y)
            score = local_score(errors)
        scores.extend(score.tolist())
        maps.extend(errors.cpu().numpy())
    return np.array(scores), np.array(maps)


def run_model(version, validation, test):
    if version == "patch":
        saved = torch.load(BANK_FILE, map_location="cpu", weights_only=True)
        assert saved["validation"] == [p.name for p in validation]
        network = load_network()
        bank = saved["bank"].to(DEVICE)
        scores = []
        maps = []
        for start in range(0, len(test), 4):
            score, heat = predict_batch(network, bank, test[start:start+4])
            scores.extend(score.tolist())
            maps.extend(heat.numpy())
        return np.array(scores), np.array(maps), saved["threshold"]

    if version == "v1":
        model = Autoencoder()
        file = OUT / "best.pt"
    else:
        model = AutoencoderV2()
        file = OUT / "v2/best.pt"
    saved = torch.load(file, map_location="cpu", weights_only=True)
    assert saved["validation"] == [p.name for p in validation]
    model.load_state_dict(saved["weights"])
    model.to(DEVICE).eval()
    normal_scores, _ = reconstruct(model, validation, version)
    threshold = np.quantile(normal_scores, 0.95)
    scores, maps = reconstruct(model, test, version)
    return scores, maps, threshold


@torch.inference_mode()
def compare():
    torch.set_num_threads(4)
    _, validation = split_data()
    test = sorted((DATA / "test").glob("*/*.png"))
    categories = np.array([p.parent.name for p in test])
    labels = categories != "good"
    masks = np.stack([load_mask(p) for p in test])
    assert np.array_equal(masks.any(axis=(1, 2)), labels)
    summary = [["method", "image_auc", "pixel_auc", "threshold", "TN", "FP", "FN", "TP"]]
    predictions = [["method", "path", "score", "predicted_defect", "actual_defect"]]
    for method in ["v1", "v2", "patch"]:
        scores, maps, threshold = run_model(method, validation, test)
        assert maps.shape == masks.shape and np.isfinite(maps).all()
        predicted = scores > threshold
        tn, fp, fn, tp = confusion_matrix(labels, predicted).ravel()
        image_auc = roc_auc_score(labels, scores)
        pixel_auc = roc_auc_score(masks.ravel(), maps.ravel())
        row = [method, image_auc, pixel_auc, threshold, tn, fp, fn, tp]
        print(*row)
        summary.append(row)
        for i, path in enumerate(test):
            predictions.append([method, path.relative_to(DATA).as_posix(), scores[i],
                                int(predicted[i]), int(labels[i])])
        for category in sorted(set(categories)):
            group = categories == category
            print(category, predicted[group].sum(), "flagged out of", group.sum())
        # One example per class, always the first filename.
        examples = []
        for name in ["good", "bent", "color", "flip", "scratch"]:
            index = np.where(categories == name)[0][0]
            examples.append(maps[index])
        np.save(OUT / (method + "_examples.npy"), examples)

    with (OUT / "metrics.csv").open("w", newline="") as f:
        csv.writer(f).writerows(summary)
    with (OUT / "all_predictions.csv").open("w", newline="") as f:
        csv.writer(f).writerows(predictions)


if __name__ == "__main__":
    compare()
