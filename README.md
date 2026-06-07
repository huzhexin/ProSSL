# ProSSL: Progressive Semi-Supervised Learning for Specific Emitter Identification

Reproduction of the paper: *"Progressive semi-supervised learning for specific emitter identification: An iterative clustering and pseudo-label refinement approach"*

## Overview

This repository implements **ProSSL** and its strongest baseline **DCR (Dual Consistency Regularization)** for RF fingerprint-based specific emitter identification (SEI) using LoRa signals.

- **ProSSL**: Iterative clustering + dual-constraint pseudo-label refinement with uncertain class (K+1) and composite loss
- **DCR**: Weak/strong augmentation with prediction-level and feature-level consistency regularization

## Project Structure

```
ProSSL/
├── src/
│   ├── model.py          # 1D-ResNet18 backbone
│   ├── dataset.py        # LoRa IQ signal dataset loader
│   ├── train.py          # ProSSL trainer
│   ├── dcr.py            # DCR baseline trainer
│   ├── losses.py         # Loss functions (supervised, pseudo-label, unsupervised)
│   ├── clustering.py     # Iterative clustering module
│   ├── prepare_data.py   # Virtual multi-device data generation
│   └── download_data.py  # Data download utilities
├── run_main_experiment.py # Main experiment script (Table 4 reproduction)
├── requirements.txt       # Python dependencies
└── README.md
```

## Data Preparation

The dataset is generated from real LoRa IQ recordings using physical impairment simulation (IQ imbalance, PA nonlinearity, CFO, AWGN) to create 10 virtual devices:

```bash
python src/prepare_data.py
```

This produces `data/lora/lora_data.npy` (5000, 2, 8192) and `data/lora/lora_labels.npy` (5000,).

## Running Experiments

To reproduce the main experiment (Table 4 - ProSSL vs DCR across label ratios):

```bash
python run_main_experiment.py
```

This evaluates both methods at label ratios: 5%, 10%, 20%, 50%, 90%.

## Requirements

```bash
pip install -r requirements.txt
```

## Key Parameters

- Backbone: 1D-ResNet18 (2 input channels for IQ)
- Slice length: 8192 samples
- Number of classes: 10 (LoRa devices)
- Epochs: 100 per label ratio
- Optimizer: Adam, lr=1e-3

## Reference

```
Progressive semi-supervised learning for specific emitter identification:
An iterative clustering and pseudo-label refinement approach
```
