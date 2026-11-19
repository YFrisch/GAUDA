# Training and evaluation

This guide contains the reproducibility details and command reference for the GAUDA research code. For the research motivation and headline results, see the [project overview](../README.md).

## Contents

- [Installation](#installation)
- [Data](#data)
- [Configuration](#configuration)
- [Outputs and checkpoints](#outputs-and-checkpoints)
- [Training order](#training-order)
- [Paper settings](#paper-settings)
- [Evaluation](#evaluation)
- [Released artifacts](#released-artifacts)

## Installation

Python 3.10 or newer is required. A CUDA-capable environment is recommended for training.

```bash
conda create -n gauda python=3.12
conda activate gauda
pip install -e .
```

GAUDA depends on [SDS_Playground](https://github.com/MECLabTUDA/SDS_Playground) for its CaDISv2 and CholecSeg8k dataset implementations. Its regular package currently omits nested dataset modules, so replace it with an editable checkout after installing GAUDA:

```bash
git clone https://github.com/MECLabTUDA/SDS_Playground.git
pip install -e SDS_Playground
```

The installation exposes three commands:

| Command | Purpose |
|---|---|
| `gauda-train` | Train a configured paper component |
| `gauda-eval-generation` | Evaluate VQ-GAN reconstructions or joint-LDM samples |
| `gauda-eval-segmentation` | Evaluate a PHiSeg checkpoint and uncertainty estimates |

The equivalent module form, such as `python -m scripts.train`, can be used directly from the repository.

## Data

This repository does not redistribute either dataset. Obtain the datasets from their respective providers and pass the selected dataset root with `--data`. The expected directory layouts are those implemented by the installed SDS_Playground version.

> [!IMPORTANT]
> Dataset splitting is delegated unchanged to SDS_Playground. The public implementation currently shuffles individual image–mask pairs with seed 42 and then applies a 90/5/5 train/validation/test split. It does **not** use the video-level grouping used by the paper. Verify or modify the dependency's split behavior before making direct comparisons with the published results.

Supported experiment families are:

- **CaDISv2 Setting II:** 17 semantic labels, including 10 surgical tool classes;
- **CholecSeg8k:** 13 semantic labels across anatomy, tools, and background.

All provided paper configurations operate at 128 × 128 resolution.

## Configuration

Reusable data, model, diffusion, and training components live in `configs/`. Complete experiments live in `configs/experiments/{cadisv2,cholecseg8k}/` and compose component files in declaration order.

Configuration values can be changed without editing YAML by repeating `--set section.key=value`:

```bash
python -m scripts.train \
  --config configs/experiments/cadisv2/phiseg_default.yaml \
  --data /path/to/CaDISv2 \
  --devices cuda:0 \
  --set training.loader.workers=8 \
  --set training.loader.batch_size=32
```

Use `cholecseg8k` in the experiment path to run the corresponding CholecSeg8k configuration.

## Outputs and checkpoints

Each run is written below `results/<experiment>/<timestamp>/`. The resolved configuration is stored as `config.yaml`, and the best model checkpoint is stored as `best.pt`.

The experiment YAMLs use the following conventional pretrained-component paths:

```text
checkpoints/
├── cadisv2/
│   ├── image_vqgan.pt
│   ├── mask_vqgan.pt
│   └── joint_ldm.pt
└── cholecseg8k/
    ├── image_vqgan.pt
    ├── mask_vqgan.pt
    └── joint_ldm.pt
```

Populate these locations with copied checkpoints or symbolic links, or override each path on the command line as shown below.

## Training order

The joint LDM depends on separately pretrained image and mask VQ-GANs. GAUDA downstream training then depends on the frozen joint LDM.

### 1. Train the autoencoders

```bash
python -m scripts.train \
  --config configs/experiments/cadisv2/image_vqgan.yaml \
  --data /path/to/CaDISv2 \
  --devices cuda:0

python -m scripts.train \
  --config configs/experiments/cadisv2/mask_vqgan.yaml \
  --data /path/to/CaDISv2 \
  --devices cuda:0
```

### 2. Train the joint latent diffusion model

Provide the two `best.pt` files produced in the previous step:

```bash
python -m scripts.train \
  --config configs/experiments/cadisv2/joint_ldm.yaml \
  --data /path/to/CaDISv2 \
  --devices cuda:0 \
  --set model.autoencoders.image=/path/to/image_vqgan/best.pt \
  --set model.autoencoders.mask=/path/to/mask_vqgan/best.pt
```

### 3. Train the downstream segmentation model

The downstream configuration matrix provides the following variants for each dataset:

| Configuration | Classic augmentation | Adaptive sampling | Generative adaptation |
|---|:---:|:---:|:---:|
| `phiseg_default.yaml` | — | — | — |
| `phiseg_augmentation.yaml` | ✓ | — | — |
| `phiseg_adaptive_sampling.yaml` | — | ✓ | — |
| `phiseg_adaptive_sampling_augmentation.yaml` | ✓ | ✓ | — |
| `phiseg_gauda.yaml` | — | — | ✓ |
| `phiseg_gauda_augmentation.yaml` | ✓ | — | ✓ |

GAUDA requires the joint-LDM checkpoint from step 2:

```bash
python -m scripts.train \
  --config configs/experiments/cadisv2/phiseg_gauda.yaml \
  --data /path/to/CaDISv2 \
  --devices cuda:0 \
  --set gauda.ldm_checkpoint=/path/to/joint_ldm/best.pt
```

At every validation interval, GAUDA draws stochastic PHiSeg prior predictions, aggregates class-wise epistemic uncertainty, selects the most uncertain classes, and refreshes a class-conditioned synthetic batch. Subsequent real samples are randomly replaced with samples from that batch.

## Paper settings

The supplied configurations encode the following paper settings where applicable:

| Component | Setting |
|---|---|
| Input | 128 × 128 |
| Image and mask VQ-GANs | 500 epochs; batch size 16; AdamW; learning rate `5e-5` |
| Joint LDM | 5,000 epochs; batch size 80; AdamW; learning rate `3e-6` |
| Diffusion | 1,000 DDPM steps; conditioning dropout 0.2; guidance strength 3.0 |
| PHiSeg | 50,000 steps; batch size 100; Adam; learning rate `1e-3` |
| Validation | Every 200 downstream steps |
| GAUDA | Top 5 uncertain classes; synthetic replacement probability 0.2 |

The repository default for stochastic PHiSeg predictions is 10 and is configurable through `gauda.uncertainty_samples`. The top-k count, guidance scale, replacement probability, synthetic batch size, and validation interval are also configurable.

## Evaluation

Generation evaluation supports VQ-GAN reconstruction metrics and joint-LDM sample export with FID and KID:

```bash
gauda-eval-generation vqgan \
  --checkpoint /path/to/image_vqgan/best.pt \
  --data /path/to/CaDISv2 \
  --device cuda:0

gauda-eval-generation ldm \
  --checkpoint /path/to/joint_ldm/best.pt \
  --data /path/to/CaDISv2 \
  --samples 1000 \
  --device cuda:0
```

Segmentation evaluation reports Dice, IoU, average precision, and class-wise uncertainty summaries:

```bash
gauda-eval-segmentation \
  --checkpoint /path/to/phiseg/best.pt \
  --data /path/to/CaDISv2 \
  --uncertainty-samples 10 \
  --device cuda:0
```

Metrics are written as JSON. Reconstruction examples and generated image–mask pairs are exported as PNG files. Joint-LDM conditioning vectors are stored alongside each generated pair.

Use the built-in help for all options:

```bash
gauda-train --help
gauda-eval-generation --help
gauda-eval-segmentation --help
```

## Released artifacts

This repository releases code and configuration only. It does currently **not** include datasets, pretrained weights, generated samples, or experiment outputs.
