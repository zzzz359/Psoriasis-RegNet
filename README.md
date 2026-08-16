# Psoriasis-RegNet & Psoriasis-GAN

PyTorch implementation of the dual-branch framework for objective psoriasis
severity assessment and virtual lesion simulation.

| Model | Task | Architecture |
|-------|------|--------------|
| **Psoriasis-RegNet** | Objective E/S/I severity regression | ResNet-50 (ISIC-2019 pretrained), GAP, three FC-512–ReLU–FC-1 heads, multi-task Smooth-L1 loss |
| **Psoriasis-GAN** | Virtual lesion simulation | Conditional StyleGAN2-ADA (MLP_z + MLP_c, AdaIN synthesis), WGAN-GP |

The framework is evaluated against seven baselines (Random Forest, VGG-16,
ResNet-50, EfficientNet-B4 single/multi-task, ViT-Base/16, U-Net++ +
regression) using MAE, PCC, and FID metrics, with ablation studies and
external validation with subtype-stratified analysis.

## Installation

```bash
pip install -r requirements.txt
```

## Data

Images are stored under `data/images/` with labels in `data/annotations.csv`
(columns `filename, E, S, I, split, subtype, source`).

## Training

```bash
# Psoriasis-RegNet
python scripts/train_regnet.py --model regnet --config configs/regnet.yaml \
    --ann data/annotations.csv --out runs/regnet

# Baselines (vgg16, resnet50, efficientnet_b4, efficientnet_b4_mtl, vit_base, unetpp)
python scripts/train_regnet.py --model efficientnet_b4_mtl \
    --config configs/regnet.yaml --ann data/annotations.csv --out runs/efficientnet_b4_mtl

# Psoriasis-GAN
python scripts/train_gan.py --config configs/gan.yaml \
    --ann data/annotations.csv --out runs/gan
```

## Evaluation

```bash
python scripts/evaluate.py --model regnet \
    --checkpoint runs/regnet/regnet_best.pt --config configs/regnet.yaml \
    --ann data/annotations.csv --out runs/regnet/eval
```

## Generating virtual lesions

```bash
python scripts/generate_lesions.py \
    --gan-checkpoint runs/gan/psoriasis_gan_final.pt \
    --config configs/gan.yaml --sweep E --out runs/gan/generated
```

## Analysis report

The complete analysis report is provided as `analysis_pipeline.Rmd`, rendered
to `analysis_pipeline.html` and `analysis_pipeline.pdf`.

## Tests

```bash
pytest -q
```
