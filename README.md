# LTV: Learnable Total Variation with Lambda Mapping for Low-Dose CT Denoising

**LTV (Learnable Total Variation)** is a hybrid framework for Low-Dose CT (LDCT)
denoising that couples an unrolled optimization solver with a deep
learning-based regularization predictor.

This repository contains the official PyTorch implementation of the paper:

> **"Learnable Total Variation with Lambda Mapping for Low-Dose CT Denoising"**

The framework unrolls the Primal-Dual Hybrid Gradient (PDHG) algorithm into a
differentiable network, where a **LambdaNet** (U-Net) predicts pixel-wise
regularization parameters ($\lambda$) and the solver learns optimal step sizes
($\tau, \sigma, \theta$) dynamically.

## 🚀 Key Features

- **Deep Unrolling:** Implements a learnable, differentiable version of the
  Chambolle-Pock algorithm ($T=20$ iterations).
- **Spatially Adaptive Regularization:** LambdaNet predicts a local
  regularization map, applying strong smoothing in flat regions and preserving
  details near edges.
- **Learnable Solver:** Step sizes ($\tau, \sigma$) and relaxation ($\theta$)
  are learned parameters, not fixed hyperparameters.
- **Advanced Loss Engine:**
  - **Perceptual Loss (VGG16):** Preserves texture details.
  - **Structure-Lambda Alignment:** Forces $\lambda$ values to align with
    anatomical boundaries.
  - **Lambda Consistency:** Enforces spatial smoothness in the regularization
    map.

## 📂 Directory Structure

```text
learnable_tv_for_ldct/
├── configs/
│   └── config.py          # Centralized hyperparameter configuration
├── core/
│   └── loss.py            # Advanced Loss Engine (Perceptual, Edge-Aware)
├── dataset/
│   ├── loader.py          # PyTorch Dataset & DataLoader
│   ├── preprocess.py      # Automated .npz data scanning and splitting
│   └── transforms.py      # Data normalization (-1 to 1) and augmentation
├── models/
│   ├── lambdanet.py       # U-Net for parameter prediction
│   └── tv_solver.py       # Differentiable Unrolled TV Solver
├── utils/
│   ├── logger.py          # JSON logging utilities
│   ├── mapping.py         # Lambda mapping logic
│   ├── metrics.py         # PSNR & SSIM calculations
│   └── visualization.py   # Plotting tools
├── inference.py           # Script for testing on single images
├── LICENSE                # GPL v3.0 license
├── train.py               # Main training script
├── requirements.txt       # Dependencies
├── .gitignore             # Git ignore file
└── README.md              # Project documentation
```

## 📊 Benchmark Results

Quantitative results on the test set (DeepLesion with LoDoPaB-style noise
simulation):

| Method                 |    PSNR (dB)     |       SSIM        |
| :--------------------- | :--------------: | :---------------: |
| Noisy Input (Low Dose) |   23.04 ± 2.13   |   0.704 ± 0.075   |
| Classical TV           |   27.99 ± 1.38   |   0.816 ± 0.124   |
| FBP + U-Net            |   26.48 ± 1.39   |   0.784 ± 0.091   |
| **LTV (Ours)**         | **29.36 ± 1.69** | **0.836 ± 0.123** |

## 🛠️ Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/itu-biai/learnable_tv_for_ldct.git
   cd learnable_tv_for_ldct
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### 1. Data Preparation

The model expects `.npz` files containing `noisy` and `gt` (ground truth)
arrays.

- **Note:** Data is normalized to **[-1, 1]** internally during training to
  match the Tanh activation of the LambdaNet, although the original paper
  mentions [0, 1] for visualization.

To scan your dataset folder and create split lists:

```bash
python dataset/preprocess.py
```

### 2. Training

To start training (results will be saved to `tv_outputs/`):

```bash
python train.py
```

### 3. Inference / Testing

To test the model on a random sample from the test set and visualize the
results:

```bash
python inference.py
```

## 📜 License

This project is licensed under the **GNU General Public License v3.0**. See the
`LICENSE` file for details.

## 🤝 Citation

If you use this code, please cite our paper:

```bibtex
@article{basak2025learnable,
  title={Learnable Total Variation with Lambda Mapping for Low-Dose CT Denoising},
  author={Basak, Yusuf Talha and Unal, Mehmet Ozan and Ertas, Metin and Yildirim, Isa},
  journal={arXiv preprint arXiv:2511.10500},
  year={2025}
}
```
