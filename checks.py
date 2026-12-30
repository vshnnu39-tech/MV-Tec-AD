"""Quick checks on real images. No saved weights are changed."""
import csv
import math
import torch
from torch.utils.data import DataLoader
from data_utils import DATA, DEVICE, OUT, load_image, split_data
from train import run_epoch
from autoencoder import Autoencoder
from v2 import AutoencoderV2, reconstruction_loss
from patches import BANK_FILE, load_network, predict_batch


def check_training():
    training, validation = split_data()
    assert len(training) == 176 and len(validation) == 44
    assert set(training).isdisjoint(validation)
    batch = torch.stack([load_image(p) for p in training[:2]])
    loader = DataLoader(batch, batch_size=2)
    for model, loss in [(Autoencoder(), torch.nn.MSELoss()), (AutoencoderV2(), reconstruction_loss)]:
        model.to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters())
        value = run_epoch(model, loader, loss, optimizer)
        assert math.isfinite(value)
        assert model.encoder.blocks[0][0].weight.grad.abs().sum() > 0
        assert math.isfinite(run_epoch(model, loader, loss))
        assert model(batch.to(DEVICE)).shape == batch.shape
        print(type(model).__name__, "passed")


@torch.inference_mode()
def check_detector():
    saved = torch.load(BANK_FILE, map_location="cpu", weights_only=True)
    network = load_network()
    bank = saved["bank"].to(DEVICE)
    count = 0
    with (OUT / "all_predictions.csv").open() as f:
        for row in csv.DictReader(f):
            if row["method"] != "patch":
                continue
            path = DATA / row["path"]
            score, heat = predict_batch(network, bank, [path])
            assert heat.shape == (1, 256, 256)
            assert int(score.item() > saved["threshold"]) == int(row["predicted_defect"])
            count += 1
    assert count == 115
    print(count, "individual decisions agree with batch evaluation")


if __name__ == "__main__":
    torch.set_num_threads(4)
    check_training()
    check_detector()
