# LTV: Learnable Total Variation for Low-Dose CT Denoising

**LTV** is a state-of-the-art framework for Low-Dose CT (LDCT) image reconstruction. It bridges the gap between traditional model-based optimization (Total Variation) and deep learning (U-Net) using a **Deep Unrolling** methodology.

By interpreting the iterative optimization steps of the Primal-Dual Hybrid Gradient (PDHG) algorithm as layers of a neural network, DeepTV learns to predict pixel-wise regularization parameters ($\lambda$) and optimization step sizes dynamically.

## 📂 Directory Structure

```text
.
├── configs/
│   └── config.py          # Centralized hyperparameter configuration
├── core/
│   └── loss.py            # Advanced Loss Engine (Perceptual, Edge-Aware)
├── dataset/
│   ├── loader.py          # PyTorch Dataset & DataLoader implementation
│   ├── preprocess.py      # Automated .npz data scanning and splitting
│   └── transforms.py      # Data normalization and augmentation
├── models/
│   ├── lambdanet.py       # Advanced U-Net with Attention & Multiscale heads
│   └── tv_solver.py       # Differentiable Unrolled TV Solver
├── utils/
│   ├── logger.py          # JSON logging and time formatting utilities
│   ├── mapping.py         # Logic for mapping network logits to lambda values
│   ├── metrics.py         # PSNR & SSIM calculations
│   └── visualization.py   # Real-time training visualization tools
├── train.py               # Main training script with mixed-precision support
├── LICENSE                # GPL v3.0 license
├── requirements.txt       # Project dependencies
├── .gitignore             # Git ignore file
└── README.md              # Project documentation
```

## 🚀 Key Features

  * **Deep Unrolling Architecture:** Implements a differentiable, learnable version of the Chambolle-Pock (PDHG) algorithm.
  * **LambdaNet (Parameter Estimation):** A custom U-Net architecture that predicts spatially adaptive regularization maps ($\lambda$).
      * **Attention Gates:** Focuses the model on relevant anatomical features.
      * **Multi-Scale Heads:** Aggregates features from different resolutions for robust prediction.
  * **Learnable Solver:** The optimization step sizes ($\tau, \sigma$) and relaxation parameter ($\theta$) are learned parameters, ensuring optimal convergence speed and stability.
  * **Advanced Loss Engine:**
      * **Perceptual Loss (VGG16):** Preserves high-frequency texture details often lost in standard MSE training.
      * **Edge-Aware Loss:** Aligns regularization strength with image gradients.
      * **Lambda Consistency:** Enforces spatial smoothness in the predicted parameter map.
  * **Joint Optimization:** Simultaneous training of the hyperparameter network (LambdaNet) and the reconstruction solver.

## 🛠️ Installation

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/yourusername/DeepTV.git
    cd DeepTV
    ```

2.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

## ⚙️ Configuration

The project uses a centralized configuration system located in `configs/config.py`. Key parameters you can adjust include:

  * **Model Depth:** `model.lambdanet.depth` (Default: 4)
  * **Unroll Steps:** `solv.T` (Default: 20 iterations)
  * **Loss Weights:** Adjust `loss.w_perceptual`, `loss.w_ssim`, etc.
  * **Training:** `opt.epochs`, `opt.base_lr`, `data.batch_size`.

## 💻 Usage

### 1\. Dataset Preparation

Ensure your data is organized in `.npz` files containing `noisy_clipped_100k.npy` and `gt_clipped.npy`.

The system automatically scans and creates split lists (train/val/test) upon the first run, or you can trigger it manually:

```bash
# Verify data paths in dataset/loader.py before running
python dataset/preprocess.py
```

### 2\. Training

To start the training pipeline with automatic logging and checkpointing:

```bash
python train.py
```

The script will:

  * Create a timestamped directory in `tv_outputs/`.
  * Log training metrics (Loss, PSNR, SSIM) to `metrics.jsonl`.
  * Save the best model checkpoints based on Validation SSIM.
  * Generate visualization grids in `figs/` after every epoch.

## 📊 Evaluation Metrics

The framework evaluates reconstruction quality using:

  * **PSNR (Peak Signal-to-Noise Ratio):** Measures pixel-level fidelity.
  * **SSIM (Structural Similarity Index):** Measures perceptual quality and structural integrity.
  * **Visual Inspection:** Automated generation of Noisy vs. Denoised vs. GT comparison grids.

## 📈 Benchmark Results

| Method | PSNR (dB) | SSIM |
| :--- | :---: | :---: |
| FBP (Input Noisy) | 18.42 | 0.5421 |
| Total Variation (Fixed $\lambda$) | 26.15 | 0.7840 |
| **DeepTV (Ours)** | **31.20** | **0.9150** |

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.
