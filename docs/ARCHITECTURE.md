# Technical Documentation: Architecture & Design Choices

This document describes how the hair segmentation pipeline works and explains the choices behind it. The final model was meant to run in real time on a **Raspberry Pi 5**, so many decisions balance segmentation quality against inference cost on an embedded CPU.

---

## Table of contents

1. [Problem formulation](#1-problem-formulation)
2. [Why U-Net?](#2-why-u-net)
3. [Baseline model: `models/unet.py`](#3-baseline-model-modelsunetpy)
4. [Configurable model: `models/unetprog.py`](#4-configurable-model-modelsunetprogpy)
5. [Data pipeline: `tools/dataloader.py`](#5-data-pipeline-toolsdataloaderpy)
6. [Loss function](#6-loss-function)
7. [Training procedure](#7-training-procedure)
8. [Evaluation metrics](#8-evaluation-metrics)
9. [Dataset merging](#9-dataset-merging)
10. [Embedded deployment considerations](#10-embedded-deployment-considerations)
11. [Known limitations & future work](#11-known-limitations--future-work)

---

## 1. Problem formulation

Hair segmentation is treated as **binary semantic segmentation**: every pixel of an RGB image is labeled as either:

| Class | Index | Meaning |
|-------|-------|---------|
| Background | 0 | Anything that is not hair (face, skin, clothes, scene) |
| Hair | 1 | Hair pixels |

- **Input**: RGB image resized to `3 × 256 × 256`, normalized to `[-1, 1]`.
- **Output**: logits tensor `2 × 256 × 256`. The final mask is `argmax` over the channel dimension.

We use **two output channels** (one per class) rather than a single sigmoid channel. This makes it possible to use PyTorch's standard `nn.CrossEntropyLoss` directly and to extend the model to more classes later (for example face/skin/hair) without changing the architecture.

## 2. Why U-Net?

U-Net (Ronneberger et al., 2015) is the standard architecture for dense prediction tasks when training data is limited:

- **Encoder-decoder**: the encoder gathers context (what is hair), and the decoder recovers spatial resolution (where exactly the hair is).
- **Skip connections**: high-resolution encoder features are passed to the decoder. This matters for hair, whose boundaries are thin, irregular and highly textured (curls, loose strands).
- **Data-efficient**: works well with roughly a thousand annotated images, which matches Figaro1k (1,050 images).
- **Fully convolutional**: no dense layers, so the model is light and easy to export to embedded runtimes.

The network was **written from scratch** instead of using a pretrained backbone. This keeps the code self-contained, gives full control over model size for the Raspberry Pi, and was part of the learning goals of the project.

## 3. Baseline model: `models/unet.py`

This is the model used to produce the shipped weights `models/unet.pth` (~11.8M parameters, ~45 MB in float32).

### Topology

```
Input 3×256×256
   │
   ├─ enc1  ConvBlock 3→64        256×256 ───────────────────────────────┐ skip
   │  MaxPool 2×2                                                         │
   ├─ enc2  ConvBlock 64→128      128×128 ──────────────────────────┐     │
   │  MaxPool 2×2                                                    │     │
   ├─ enc3  ConvBlock 128→256      64×64  ─────────────────────┐     │     │
   │  MaxPool 2×2                                               │     │     │
   ├─ enc4  ConvBlock 256→512      32×32  ────────────────┐     │     │     │
   │  MaxPool 2×2                                          │     │     │     │
   └─ enc5  ConvBlock 512→512      16×16  (bottleneck)     │     │     │     │
                                                           ▼     ▼     ▼     ▼
   up4 ConvT 512→512 → concat(enc4) → 1×1 conv 1024→512 → dec4 ConvBlock 512→256   32×32
   up3 ConvT 256→256 → concat(enc3) → 1×1 conv  512→256 → dec3 ConvBlock 256→128   64×64
   up2 ConvT 128→128 → concat(enc2) → 1×1 conv  256→128 → dec2 ConvBlock 128→64   128×128
   up1 ConvT  64→64  → concat(enc1) → 1×1 conv  128→64  → dec1 ConvBlock  64→64   256×256
   │
   Dropout(0.5) → 1×1 conv 64→2 → logits 2×256×256
```

`ConvBlock` = `[Conv2d 3×3 (padding=1) → BatchNorm2d → ReLU] × n_convs`

### Design choices

| Choice | Rationale |
|--------|-----------|
| **One convolution per block** (`n_convs=1`) instead of the two used in the original U-Net | Roughly halves the compute and parameters of each block. This is the main lever for reaching an acceptable frame rate on the Raspberry Pi 5 CPU. |
| **`padding=1` ("same" convolutions)** | Output resolution equals input resolution (256×256), so no cropping of skip connections is needed, unlike the original "valid"-padding U-Net. The mask maps 1:1 to the input. |
| **Batch Normalization** after each convolution | Stabilizes and speeds up training from scratch and reduces sensitivity to the learning rate. At inference, BN can be folded into the preceding convolution at no cost. |
| **Max pooling** for downsampling | Simple, has no parameters, and gives some translation invariance. |
| **Transposed convolution** (`kernel=4, stride=2, padding=1`) for upsampling | A learned upsampling that exactly doubles the resolution. A kernel of 4 with stride 2 avoids the uneven overlap (checkerboard artifacts) that a kernel of 3 would cause. |
| **1×1 convolution after concatenation** (`skip*` layers) | Fuses decoder and encoder features and brings the channel count back to its original value before the 3×3 block. A 1×1 conv is much cheaper than letting the 3×3 conv process twice the channels. |
| **Bottleneck capped at 512 channels** (`enc5` is 512→512 instead of 512→1024) | The deepest layers are where parameters grow fastest. Capping the width at 512 saves several million parameters with little impact on a 2-class problem. |
| **Dropout(0.5) before the classifier** | Regularization against overfitting on a small dataset (840 training images). It is automatically disabled in `model.eval()`. |
| **No softmax in `forward()`** | `nn.CrossEntropyLoss` applies `log_softmax` internally (more numerically stable). At inference, `argmax` on logits gives the same result as on probabilities. |
| **Input 256×256** | A compromise between detail along hair boundaries and inference cost, which grows with the number of pixels. It is divisible by 2⁴, as the 4 pooling stages require. |

## 4. Configurable model: `models/unetprog.py`

A generalized version of the U-Net, built in loops from two hyperparameters:

| Parameter | Effect | Explored values |
|-----------|--------|-----------------|
| `depth` | Number of encoder/decoder levels (pooling stages) | 3, 4, 5, 6 |
| `features_start` | Channels of the first level; doubled at each level | 32, 64, 128 |

The number of channels at level `i` is `features_start × 2^i`, and the bottleneck has `features_start × 2^depth` channels.

Differences from the baseline:

- **Two convolutions per block**, as in the original U-Net, for more capacity per level.
- **Symmetric decoder**: each decoder level keeps the channel count of its matching encoder level.
- **Uses `ModuleList`s and loops**, so the depth can change without rewriting the class.
- **Safety interpolation**: if an upsampled tensor does not exactly match its skip connection (input size not divisible by `2^depth`), it is resized before concatenation.

### Why make the architecture configurable?

On an embedded target, the right model is not the most accurate one but the **most accurate one that meets the frame-rate budget**. The number of parameters grows roughly as `features_start² × 4^depth`, so these two knobs give a wide range of model sizes:

- `features_start=32, depth=4` → ~9.2M parameters, small and fast, suited to real time on the Pi.
- `features_start=64, depth=4` → ~37M parameters, close to the classic U-Net.

`scripts/train_configurable.py` prints the parameter count and the estimated size in MB for each configuration and logs everything to TensorBoard, so configurations can be compared side by side.

## 5. Data pipeline: `tools/dataloader.py`

### `SegmentationDataset`

- Reads `images/*.jpg` and the matching `masks/*-gt.pbm` (Figaro1k naming: `FrameXXXXX-org.jpg` ↔ `FrameXXXXX-gt.pbm`).
- Applies augmentations **on PIL images before tensor conversion**, so geometric transforms can be applied to image and mask together.
- Final transforms:
  - image: `Resize(256,256)` → `ToTensor()` → `Normalize(mean=0.5, std=0.5)`, giving values in `[-1, 1]`;
  - mask: `Resize(256,256)` → `ToTensor()` → `squeeze` → `long`, giving class indices `{0, 1}`.

### Augmentation strategy

Figaro1k is small, so heavy augmentation is the main tool against overfitting and for robustness to real webcam conditions. Each augmentation is applied independently with probability `augmentation_prob` (default `0.5`).

**Geometric augmentations (image and mask together):**

| Augmentation | Parameters | Why |
|--------------|------------|-----|
| Horizontal flip | - | Hair is roughly left-right symmetric; doubles the effective data. |
| Rotation | ±15° | Head tilt in front of a webcam. |
| Zoom (center crop + resize) | 80% to 120% | Distance to the camera varies. |
| Translation | up to ±10% | The subject is not always centered. |
| Brightness / contrast | ×0.8 to ×1.2 | Indoor lighting varies a lot. |

Masks are always resampled with **`NEAREST`** interpolation so they stay strictly binary, while images use `BILINEAR`.

**Photometric noise (image only):**

| Augmentation | Parameters | Why |
|--------------|------------|-----|
| Gaussian noise | σ from 10 to 30 | Sensor noise of low-cost webcams, especially in low light. |
| Salt & pepper noise | 1% to 3% of pixels | Robustness to isolated faulty pixels or compression artifacts. |
| Gaussian blur | radius 0.5 to 1.5 | Defocus and motion blur in live video. |
| Color jitter | channel permutation, saturation ×0.5 to ×1.5 | Avoids learning hair color as the feature. This is important because the application recolors hair, so the model must recognize hair of any color. |

Noise is never applied to the mask, because the ground truth must stay exact.

### Train / validation split

`get_dataloaders()` uses `sklearn.model_selection.train_test_split` with a fixed `random_state=42` for a reproducible split. The validation loader uses `batch_size=1` so each validation image can be saved individually to `res/`.

## 6. Loss function

### Used in training: `nn.CrossEntropyLoss`

With two output channels, softmax cross-entropy is mathematically equivalent to binary cross-entropy on the hair probability. The PyTorch implementation:
- is vectorized and runs on the GPU,
- fuses `log_softmax` and the negative log-likelihood, which is numerically stable.

### Reference implementation: `models/loss.py`

`cross_entropy_loss()` is a **hand-written, pixel-by-pixel binary cross-entropy** with explicit loops over batch, height and width, plus clamping to avoid `log(0)`. It is kept for **educational purposes**, to show exactly what the loss computes. It is **not used** in training, because Python loops over 256×256 pixels are orders of magnitude slower than the vectorized built-in.

## 7. Training procedure

| Setting | `scripts/train.py` (baseline) | `scripts/train_configurable.py` |
|---------|-------------------------------|---------------------------------|
| Model | `Unet` (`models/unet.py`) | `Unet` (`models/unetprog.py`) |
| Optimizer | Adam, lr = 1e-4 | Adam, lr = 1e-4 |
| Loss | CrossEntropyLoss | CrossEntropyLoss |
| Epochs | 4 (smoke test on `Figaro1k_small`) | 100 |
| Batch size | 9 | 4 |
| Validation split | 30% | 20% |
| Checkpointing | Final weights → `models/unet.pth` | Best validation accuracy → `models/unetprog_f{F}_d{D}_best_new_data.pth` |
| Logging | Console | Console + TensorBoard (loss, accuracy, LR, model graph) |

- **Adam with lr = 1e-4** is a robust default for training a CNN with BatchNorm from scratch, and needs little tuning.
- **Keeping only the best checkpoint**, chosen on validation, prevents overfitting in later epochs from overwriting a better model.
- At every validation pass, the input image, ground truth and prediction are written to `res/` for visual inspection.

## 8. Evaluation metrics

### Pixel accuracy (during training)

The share of correctly classified pixels. It is cheap and used for monitoring, but it can be **misleading for segmentation**: if hair covers 20% of the image, a model that predicts "background" everywhere already scores 80%.

### Intersection over Union (`scripts/evaluate_iou.py`)

The reference metric for segmentation quality:

```
IoU = TP / (TP + FP + FN)
```

- TP: hair pixels predicted as hair
- FP: background pixels predicted as hair
- FN: hair pixels predicted as background

The script:
1. runs the model on every test image,
2. **upsamples the predicted mask back to the original resolution** (`NEAREST`) so IoU is measured at native resolution, not at 256×256,
3. reports the mean, median, min, max and standard deviation of IoU, plus a histogram of the scores (≥0.9 / 0.7–0.9 / 0.5–0.7 / <0.5),
4. writes per-image scores to `resultats_iou.txt`.

## 9. Dataset merging

`scripts/merge_datasets.py` builds a single `dataset_fusion/` directory from:

- **Figaro1k**: unconstrained scenes, many hairstyles, often seen from behind. This is the diversity of hair texture.
- **CelebAMask-HQ**: 30k frontal, well-lit faces with fine-grained part masks. Its `*_hair.png` masks are extracted and converted to binary PBM. This is the closest match to the target use case (a person facing a webcam).

Files are prefixed by source (`figaro_train_`, `figaro_test_`, `celeba_`) to avoid name collisions and to make it possible to track per-source statistics afterwards. The script checks image and mask counts and pairing at the end.

## 10. Embedded deployment considerations

The model was deployed on a **Raspberry Pi 5** (quad-core Cortex-A76 CPU, no CUDA GPU) with a USB webcam. Constraints and how they shaped the design:

| Constraint | Response in the design |
|------------|------------------------|
| CPU-only inference | Lightweight blocks (1 conv per block), 512-channel cap, 1×1 fusion convolutions. |
| Real-time frame rate | Fixed 256×256 input. Inference cost scales with the number of pixels. |
| Limited RAM | ~12M parameters (~45 MB float32), which fits easily in the Pi's memory. |
| Train on GPU, run on CPU | Weights are saved as a `state_dict` and loaded with `map_location=device`, so the same file works on both. |
| Faithful preprocessing | Inference uses exactly the training preprocessing (`Resize 256`, `Normalize 0.5/0.5`). This is mandatory to avoid a train/deploy mismatch. |

The real-time loop on the Pi is: capture → preprocess → forward pass → `argmax` → upscale the mask to frame size → blend a color into the hair region → display.

## 11. Known limitations & future work

Things we would improve with more time:

- **Validation set augmentation**: the train/validation split is made on a dataset object that applies augmentation, so validation images are augmented too. Validation scores are therefore noisy. A separate, non-augmented validation dataset would make model selection more reliable.
- **Selection metric**: the best checkpoint is chosen on pixel accuracy, while IoU is a better indicator for segmentation. Selecting on validation IoU (or Dice) would be more meaningful.
- **Loss**: class imbalance (much more background than hair) could be handled with a Dice loss or a combined CE + Dice loss.
- **Model compression for the Pi**: post-training INT8 quantization, BatchNorm folding, and export to ONNX / TFLite / NCNN would increase frame rate substantially.
- **Lighter backbone**: depthwise-separable convolutions (MobileNet-style encoder) would further reduce compute.
- **Color spaces**: comparing RGB input with other encodings such as HSV, and building a full comparison table of performance across configurations.
- **Temporal consistency**: smoothing masks across consecutive video frames would reduce flicker in the live demo.
