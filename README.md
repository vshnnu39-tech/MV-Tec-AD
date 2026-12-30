# Metal nut defect detection

Can a model trained on defect-free nuts locate a scratch? This PyTorch project compares two convolutional autoencoders with a simplified PatchCore-style detector on the **metal nut** category of MVTec AD.

The patch detector flagged **92 of 93 defective nuts** and **2 of 22 good nuts**. The heatmap highlights regions to inspect. The output is a binary decision and a distance score, with no defect-type prediction.

## Results on the 115 test images

| Method | Image AUROC | Pixel AUROC | Defects found / 93 | False alarms / 22 |
|---|---:|---:|---:|---:|
| V1 mean squared error | 0.2757 | 0.7255 | 2 | 2 |
| V2 structural + local error | 0.5567 | 0.7391 | 16 | 1 |
| ResNet patch distances | 0.9976 | 0.9808 | 92 | 2 |

The patch detector found 25/25 bent, 21/22 discoloured, 23/23 flipped and 23/23 scratched nuts. Precision was 92/94 (97.9%), recall was 92/93 (98.9%) and specificity was 20/22 (90.9%). See [metrics](results/metrics.csv) and [per-image predictions](results/all_predictions.csv) for raw scores and decisions.

![Model comparison](results/comparison.png)

Each column uses a shared colour scale across the five examples. The white mask shows the labelled defect. V1 often emphasizes normal edges. V2 responds to surface structure, including normal texture. Patch distances highlight the unusual region more clearly on the discoloured example. The methods also differ in input resolution and pretraining, so the comparison cannot isolate one cause for the improvement.

![All three patch detector mistakes](results/mistakes.png)

The small mark in color/004 scored 2.038, below 2.066. Two normal examples crossed the threshold. Lowering it may catch more defects at the cost of rejecting more good nuts.

## Evaluation protocol and limits

- Split 220 normal images with seed 42 into 176 training and 44 validation. The 50-epoch autoencoders use Adam, initial learning rate 0.001, batch size 16, cosine decay and lowest validation loss. V1 and V2 loss values have different meanings.
- Each threshold is the 95th percentile of that model's 44 normal validation scores. Only the test stage uses defect labels and masks. V1 results informed later experiments, so this comparison is exploratory. Collect fresh data before making deployment claims.
- Image AUROC measures ranking across thresholds. Pixel AUROC pools all test pixels, including good images, at 256 × 256. Masks use nearest-neighbour resizing. A high pixel AUROC does not guarantee a precise outline or a usable segmentation threshold.
- This is a small single-category benchmark with only 22 normal test cases. Ground-truth masks are used for evaluation only. A new production line needs new normal samples, calibration and independent testing.

## Run one inspection

Use Python 3.13 with the packages in [requirements.txt](requirements.txt). The original run used a laptop RTX 4060 with CUDA 12.6. The scripts also select CPU when CUDA is unavailable.

1. Download the metal nut category from [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). Put the extracted folders under `data/metal_nut/` so that `train/good/000.png`, `test/scratch/000.png` and `ground_truth/scratch/000_mask.png` exist inside it.
2. From the project root, create and activate a Python environment. On Windows PowerShell use the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies, build the normal patch bank and score an example. The first run downloads the pretrained ResNet-18 weights if they are absent from the local cache.

```bash
python -m pip install -r requirements.txt
python patches.py
python predict.py data/metal_nut/test/scratch/000.png
```

Open `results/inspections/scratch_000.png` to see the prediction. The example scored approximately 2.281 against a threshold of 2.066. Scores are distances, not probabilities. On Windows, [Inspect.cmd](Inspect.cmd) starts a file picker after setup if Python includes Tk.

## Reproduce the comparison

After building the bank, run the following in order. Training replaces local checkpoints. The comparison rewrites the saved metrics and the report regenerates the figures.

```bash
python train.py --version v1
python train.py --version v2
python compare.py
python report.py
python checks.py
```

The checks run one optimizer step on fresh copies of both autoencoders and compare all 115 single-image decisions with the batch evaluation. GPU scores can vary slightly with batch size. V1 was originally trained before the training script was simplified, so random initialization and results can vary between runs.

## Read the code in this order

1. **Walkthrough.ipynb** — use the project .venv kernel. Follow one photo from RGB pixels to a verdict. The first part needs the V1 checkpoint. The second uses the patch bank.
2. **data_utils.py** — PIL reads height, width, channels. PyTorch needs channels, height, width. Divide by 255 to get values in [0, 1].
3. **encoder.py and autoencoder.py** — follow the four downsampling and four upsampling layers. Run autoencoder.py for a shape trace. The model tries to reconstruct its own input.
4. **train.py and v2.py** — read run_epoch first. During training, backward computes gradients and Adam updates the weights. During validation the weights stay fixed. V2 changes the decoder to upsampling followed by convolutions. It combines squared error and local structural dissimilarity (7 × 7 windows). For detection it smooths the error map and averages its highest 1% of pixels.
5. **patches.py** — read extract_patches, build_bank, then predict_batch. The frozen ImageNet ResNet-18 provides features, so there is no optimizer here.
6. **predict.py** handles one photo. **compare.py** evaluates all three methods. **report.py** draws examples and mistakes. **evaluate.py** is the original V1 plot script.

## How the patch detector works

| One image | Shape | Meaning |
|---|---|---|
| RGB input | 3 × 384 × 384 | Resized from the original |
| ResNet layer 2 | 128 × 48 × 48 | Local patterns |
| ResNet layer 3 | 256 × 24 × 24 | Wider context |
| Joined grid | 384 × 48 × 48 | Average nearby features, resize layer 3 and concatenate channels |
| Rows | 2,304 × 384 | One feature vector per location |
| Normal memory | 101,376 × 384 | Random quarter of 176 × 2,304 normal patches |
| Nearest distances | 48 × 48 | One anomaly score per location |

For each query patch, torch.cdist computes its Euclidean distance to the stored examples. A row minimum finds its nearest match. The maximum of those minima is the image score. A high maximum means at least one region has no close match. The 48 × 48 map is enlarged for visualization. This is a simplified PatchCore-style method with random sampling and direct nearest-neighbour scoring.

## References and data credit

- Bergmann et al., [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), CVPR 2019. Source photographs and masks copyright 2019 MVTec Software GmbH. The example figures resize the originals and combine them with generated error maps. The images and adapted figures are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265), CVPR 2022. This implementation samples patches randomly and scores the largest nearest-neighbour distance.
