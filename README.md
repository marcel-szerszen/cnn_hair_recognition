# Real-Time Hair Segmentation with U-Net: from PyTorch to Raspberry Pi 5

> Semantic segmentation of human hair with a U-Net convolutional neural network, trained in PyTorch and deployed on a **Raspberry Pi 5** with a webcam to recolor people's hair **in real time**.

Engineering school project (2nd year), **ENSEIRB-MATMECA** (Bordeaux INP), Embedded Systems track.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Target](https://img.shields.io/badge/Target-Raspberry%20Pi%205-c51a4a)
![Task](https://img.shields.io/badge/Task-Semantic%20Segmentation-green)

---

## Overview

The goal is to detect, pixel by pixel, which part of an image is **hair**. The resulting binary mask can then be used to apply effects such as changing hair color on a live video stream.

The project has two parts:

| Part | Description | Location |
|------|-------------|----------|
| **1. Model design & training** | U-Net built from scratch in PyTorch, trained on the Figaro1k dataset (optionally merged with CelebAMask-HQ), with a custom data augmentation pipeline and IoU evaluation. | **This repository** |
| **2. Embedded deployment** | The trained model runs on a Raspberry Pi 5 with a USB webcam. Each frame is segmented and the hair region is recolored on screen in real time. | Separate project |

```
 Webcam frame ──► Resize 256×256 ──► U-Net ──► argmax ──► Hair mask ──► Recolor hair ──► Display
                  + normalize         (2-class logits)       (0/1)        (blend in mask)
```

## Key features

- **U-Net from scratch**: encoder-decoder with skip connections, written directly in PyTorch (no pretrained backbone).
- **Two model variants**:
  - `models/unet.py`: a lightweight, fixed 5-level U-Net (~11.8M parameters). This is the shipped model.
  - `models/unetprog.py`: a configurable U-Net (`depth`, `features_start`) for exploring the trade-off between accuracy and embedded cost.
- **Custom augmentation pipeline**: geometric transforms (flip, rotation, zoom, translation) applied to image and mask together, plus photometric noise (Gaussian, salt & pepper, blur, color jitter) applied to the image only.
- **Dataset merging**: a tool that merges Figaro1k and CelebAMask-HQ into a single training set.
- **Evaluation**: per-image and aggregate **IoU** (Intersection over Union) on the test split.
- **Experiment tracking**: TensorBoard logging and best-checkpoint saving.

## Repository structure

```
.
├── models/                     # Network definitions and trained weights
│   ├── unet.py                 # Baseline U-Net (5 levels, 1 conv per block)
│   ├── unetprog.py             # Configurable U-Net (depth / width as parameters)
│   ├── loss.py                 # Hand-written binary cross-entropy (reference implementation)
│   └── unet.pth                # Trained weights for models/unet.py
│
├── tools/
│   └── dataloader.py           # Dataset class, augmentation pipeline, train/val split
│
├── scripts/                    # Entry points (run from the repository root)
│   ├── train.py                # Train the baseline U-Net
│   ├── train_configurable.py   # Train the configurable U-Net + TensorBoard logging
│   ├── infer.py                # Predict the hair mask of a single image
│   ├── evaluate_iou.py         # Compute IoU over the test set
│   └── merge_datasets.py       # Merge Figaro1k + CelebAMask-HQ into one dataset
│
├── dataset/
│   ├── Figaro1k/               # 840 train / 210 test images with hair masks
│   └── Figaro1k_small/         # 9-image subset for quick smoke tests
│
├── res/                        # Validation outputs written during training
├── docs/
│   └── ARCHITECTURE.md         # Design choices and technical documentation
├── requirements.txt
└── LICENSE
```

## Getting started

### Installation

```bash
git clone https://github.com/platinik/data_iah.git
cd data_iah
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Usage

All scripts use paths relative to the repository root (`models/`, `tools/`, `dataset/`, `res/`). Run them as **modules from the root**:

```bash
# Train the baseline U-Net (default: quick run on Figaro1k_small)
python -m scripts.train

# Compute IoU of models/unet.pth on the Figaro1k test set
python -m scripts.evaluate_iou

# Predict the mask of a single image (set the IMAGE constant at the top of the script)
python -m scripts.infer

# Merge Figaro1k + CelebAMask-HQ (CelebAMask-HQ must be downloaded into dataset2/)
python -m scripts.merge_datasets

# Train the configurable U-Net and follow it in TensorBoard
python -m scripts.train_configurable
tensorboard --logdir runs
```

Hyperparameters (dataset path, batch size, epochs, `DEPTH`, `FEATURES_START`, ...) are set as constants at the top of each script.

## Datasets

| Dataset | Content | Usage |
|---------|---------|-------|
| [Figaro1k](http://projects.i-ctm.eu/en/project/figaro-1k) | 1,050 unconstrained hair images with manual masks (840 train / 210 test) | Main training and test set (included in `dataset/`) |
| [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) | 30,000 face images with part masks, including `hair` | Optional extra training data (not included; download it separately) |

Figaro1k masks are binary `.pbm` files named `FrameXXXXX-gt.pbm`, matching `FrameXXXXX-org.jpg`.

## Embedded deployment (Raspberry Pi 5)

The trained `unet.pth` was deployed on a Raspberry Pi 5 connected to a webcam, as a separate project. For each captured frame:

1. The frame is resized to 256×256 and normalized exactly as during training.
2. The U-Net produces 2-class logits, and `argmax` gives the binary hair mask.
3. The mask is upscaled to the frame size and used to blend a new color into the hair region only.
4. The result is shown on screen in real time.

The embedded constraints (CPU-only inference, limited memory, frame-rate target) explain several design choices in the model, such as one convolution per block and a 256×256 input. These are covered in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Documentation

See **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** for:
- a detailed description of both U-Net variants,
- the reasoning behind each architectural choice,
- the data pipeline and augmentation strategy,
- the loss function and evaluation metrics,
- known limitations and possible improvements.

## Tech stack

**Python** · **PyTorch** · **torchvision** · **NumPy** · **Pillow** · **scikit-learn** · **TensorBoard** · **Raspberry Pi 5**

## Authors

**Marcel Szerszen**, in collaboration with **Luc Charles** and **Othmane Sajid** (ENSEIRB-MATMECA).

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

- U-Net: O. Ronneberger, P. Fischer, T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Figaro1k: M. Svanera, U. R. Muhammad, R. Leonardi, S. Benini, *Figaro, hair detection and segmentation in the wild*, ICIP 2016.
- CelebAMask-HQ: C.-H. Lee, Z. Liu, L. Wu, P. Luo, *MaskGAN: Towards Diverse and Interactive Facial Image Manipulation*, CVPR 2020.
