````markdown
# LTV: Learnable Total Variation with Lambda Mapping for Low-Dose CT Denoising

**LTV (Learnable Total Variation)** is a hybrid framework for Low-Dose CT (LDCT) denoising that couples an unrolled optimization solver with a deep learning-based regularization predictor.

This repository contains the official PyTorch implementation of the paper:
> **"Learnable Total Variation with Lambda Mapping for Low-Dose CT Denoising"**

The framework unrolls the Primal-Dual Hybrid Gradient (PDHG) algorithm into a differentiable network, where a **LambdaNet** (U-Net) predicts pixel-wise regularization parameters ($\lambda$) and the solver learns optimal step sizes ($\tau, \sigma, \theta$) dynamically.

## 🚀 Key Features

* **Deep Unrolling:** Implements a learnable, differentiable version of the Chambolle-Pock algorithm ($T=20$ iterations).
* **Spatially Adaptive Regularization:** LambdaNet predicts a local regularization map, applying strong smoothing in flat regions and preserving details near edges.
* **Learnable Solver:** Step sizes ($\tau, \sigma$) and relaxation ($\theta$) are learned parameters, not fixed hyperparameters.
* **Advanced Loss Engine:**
    * **Perceptual Loss (VGG16):** Preserves texture details.
    * **Structure-Lambda Alignment:** Forces $\lambda$ values to align with anatomical boundaries.
    * **Lambda Consistency:** Enforces spatial smoothness in the regularization map.

## 📂 Directory Structure

```text
DeepTV/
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
├── train.py               # Main training script
├── requirements.txt       # Dependencies
├── .gitignore             # Git ignore file
└── README.md              # Project documentation
````

## 📊 Benchmark Results

Quantitative results on the test set (DeepLesion with LoDoPaB-style noise simulation):

| Method | PSNR (dB) | SSIM |
| :--- | :---: | :---: |
| Noisy Input (Low Dose) | 23.04 ± 2.13 | 0.704 ± 0.075 |
| Classical TV | 27.99 ± 1.38 | 0.816 ± 0.124 |
| FBP + U-Net | 26.48 ± 1.39 | 0.784 ± 0.091 |
| **LTV (Ours)** | **29.36 ± 1.69** | **0.836 ± 0.123** |

## 🛠️ Installation

1.  **Clone the repository:**

    ```bash
    git clone [https://github.com/yourusername/DeepTV.git](https://github.com/yourusername/DeepTV.git)
    cd DeepTV
    ```

2.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

## 💻 Usage

### 1\. Data Preparation

The model expects `.npz` files containing `noisy` and `gt` (ground truth) arrays.

  * **Note:** Data is normalized to **[-1, 1]** internally during training to match the Tanh activation of the LambdaNet, although the original paper mentions [0, 1] for visualization.

To scan your dataset folder and create split lists:

```bash
python dataset/preprocess.py
```

### 2\. Training

To start training (results will be saved to `tv_outputs/`):

```bash
python train.py
```

### 3\. Inference / Testing

To test the model on a random sample from the test set and visualize the results:

```bash
python inference.py
```

## 📜 License

This project is licensed under the **GNU General Public License v3.0**. See the `LICENSE` file for details.

## 🤝 Citation

If you use this code, please cite our paper:

```text
Y. T. Basak, M. O. Unal, M. Ertas, I. Yildirim, "Learnable Total Variation with Lambda Mapping for Low-Dose CT Denoising", 2025.
```

````

---

### 2. Dosya: `inference.py` (YENİ - EKSİK OLAN PARÇA)
*(Bunu ana dizine, `train.py` yanına kaydet. Bu script, paper'daki görselleri üretmeni sağlar.)*

```python
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from configs.config import get_default_config
from models.lambdanet import build_lambdanet_from_cfg
from models.tv_solver import TVDenoiseUnrolled
from dataset.loader import make_loaders
from utils.visualization import _to_numpy01

def run_inference():
    # 1. Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_default_config()
    RUN_DIR = Path("tv_outputs")
    
    # Checkpoint path (Check if best model exists)
    ckpt_path = list(RUN_DIR.rglob("best_joint_by_ssim.pt"))
    if not ckpt_path:
        print("⚠️ No checkpoint found in tv_outputs/. Please train the model first.")
        return
    ckpt_path = ckpt_path[0]
    print(f"📦 Loading weights from: {ckpt_path}")

    # 2. Build Model
    lambdanet = build_lambdanet_from_cfg(cfg).to(device)
    tv_solver = TVDenoiseUnrolled(
        T=getattr(cfg.solver, "T", 20),
        tau=getattr(cfg.solver, "tau", 0.70),
        sigma_d=getattr(cfg.solver, "sigma_d", 0.70),
        theta=getattr(cfg.solver, "theta", 1.0),
        learn_steps=getattr(cfg.solver, "learn_steps", True)
    ).to(device)

    # 3. Load Weights
    checkpoint = torch.load(ckpt_path, map_location=device)
    lambdanet.load_state_dict(checkpoint["lambdanet"])
    tv_solver.load_state_dict(checkpoint["tv_solver"])
    lambdanet.eval()
    tv_solver.eval()

    # 4. Get Data
    loaders = make_loaders(cfg, RUN_DIR / "_run", seed=42)
    batch = next(iter(loaders["test"])) # Get a batch from test set
    
    y = batch["y"].to(device)
    x_gt = batch["x_gt"].to(device)

    # 5. Inference
    with torch.no_grad():
        from utils.mapping import map_logits_to_lambda_cfg
        z = lambdanet(y)
        # Use final lambda max (epoch 100) for inference
        lam = map_logits_to_lambda_cfg(z, epoch=100, cfg=cfg) 
        out = tv_solver(y, lam)
        x_hat = out["x_hat"]

    # 6. Visualize (Like Paper Fig. 2)
    idx = 0
    img_noisy = _to_numpy01(y[idx])
    img_denoised = _to_numpy01(x_hat[idx])
    img_gt = _to_numpy01(x_gt[idx])
    img_lam = lam[idx, 0].cpu().numpy()

    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 4, 1)
    plt.imshow(img_noisy, cmap='gray')
    plt.title("Noisy Input")
    plt.axis('off')

    plt.subplot(1, 4, 2)
    plt.imshow(img_denoised, cmap='gray')
    plt.title("LTV (Ours)")
    plt.axis('off')

    plt.subplot(1, 4, 3)
    plt.imshow(img_gt, cmap='gray')
    plt.title("Ground Truth")
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.imshow(img_lam, cmap='viridis')
    plt.title("Learned λ-Map")
    plt.axis('off')
    plt.colorbar(fraction=0.046, pad=0.04)

    save_path = "inference_result.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"✅ Result saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    run_inference()
````
