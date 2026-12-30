"""A small PatchCore-style detector. Start here to understand the final model."""
import torch
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import Normalize
from data_utils import load_image
from data_utils import DEVICE, OUT, split_data

BANK_FILE = OUT / "patches.pt"


def load_network():
    # ImageNet weights are frozen. We only need the convolution layers.
    network = resnet18(weights=ResNet18_Weights.DEFAULT)
    return network.to(DEVICE).eval()


def extract_patches(network, images):
    # ResNet expects each colour channel to be standardized.
    normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    x = normalize(images)
    x = network.conv1(x)
    x = network.bn1(x)
    x = network.relu(x)
    x = network.maxpool(x)
    x = network.layer1(x)

    detail = network.layer2(x)       # B x 128 x 48 x 48
    context = network.layer3(detail) # B x 256 x 24 x 24

    # Include nearby patches, then line up both grids.
    detail = F.avg_pool2d(detail, 3, stride=1, padding=1)
    context = F.avg_pool2d(context, 3, stride=1, padding=1)
    context = F.interpolate(context, size=(48, 48), mode="bilinear", align_corners=False)
    combined = torch.cat([detail, context], dim=1)

    # One row of 384 numbers per location, in left-to-right order.
    return combined.permute(0, 2, 3, 1).reshape(-1, 384)


def read_batch(paths):
    images = []
    for path in paths:
        images.append(load_image(path, size=384))
    return torch.stack(images).to(DEVICE)


def predict_batch(network, bank, paths):
    images = read_batch(paths)
    patches = extract_patches(network, images)
    distances = []
    # Small chunks keep the distance matrix within GPU memory.
    for chunk in patches.split(1024):
        pairs = torch.cdist(chunk, bank)
        nearest = pairs.min(dim=1).values
        distances.append(nearest)
        del pairs

    grid = torch.cat(distances).reshape(len(paths), 1, 48, 48)
    # The most unusual patch determines the image score.
    scores = grid.flatten(1).max(dim=1).values
    maps = F.interpolate(grid, size=(256, 256), mode="bilinear", align_corners=False)
    return scores.cpu(), maps[:, 0].cpu()


@torch.inference_mode()
def build_bank():
    torch.set_num_threads(4)
    network = load_network()
    training, validation = split_data()
    torch.manual_seed(42)
    samples = []
    for start in range(0, len(training), 8):
        images = read_batch(training[start:start+8])
        patches = extract_patches(network, images)
        # Store a random quarter of the patches to reduce memory and search time.
        order = torch.randperm(len(patches))
        samples.append(patches[order[:len(patches)//4]])
    bank = torch.cat(samples)
    print("Normal patch bank", bank.shape)

    scores = []
    for start in range(0, len(validation), 4):
        batch_scores, _ = predict_batch(network, bank, validation[start:start+4])
        scores.extend(batch_scores.tolist())
    threshold = torch.quantile(torch.tensor(scores), 0.95).item()
    print("Validation threshold", threshold)
    OUT.mkdir(exist_ok=True)
    torch.save({"bank": bank.cpu(), "threshold": threshold,
                "validation": [p.name for p in validation]}, BANK_FILE)


if __name__ == "__main__":
    build_bank()
