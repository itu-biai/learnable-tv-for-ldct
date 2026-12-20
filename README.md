# Learnable Total Variation (LTV) for Low-Dose CT Denoising

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![ISBI 2026](https://img.shields.io/badge/IEEE%20ISBI-2026-00629B.svg)](https://doi.org/10.1109/ISBI61048.2026.11515960)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FISBI61048.2026.11515960-blue.svg)](https://doi.org/10.1109/ISBI61048.2026.11515960)
[![arXiv](https://img.shields.io/badge/arXiv-2511.10500-b31b1b.svg)](https://arxiv.org/abs/2511.10500)

This repository contains the official PyTorch implementation of the paper:
**"Learnable Total Variation with Lambda Mapping for Low-Dose CT Denoising"**, published at the **2026 IEEE 23rd International Symposium on Biomedical Imaging (ISBI)**.

- 📄 IEEE Xplore: [10.1109/ISBI61048.2026.11515960](https://doi.org/10.1109/ISBI61048.2026.11515960)
- 📝 arXiv (accepted version): [2511.10500](https://arxiv.org/abs/2511.10500)

The project proposes a hybrid framework combining **Deep Learning** (LambdaNet) and **Variational Methods** (Unrolled Chambolle-Pock Solver) to achieve spatially adaptive regularization for medical image denoising.

---

##  Abstract

While Total Variation (TV) excels in noise reduction and edge preservation, its reliance on a scalar regularization parameter limits adaptivity. In this study, we present a **Learnable Total Variation (LTV)** framework coupling an unrolled TV solver with a LambdaNet that predicts a per-pixel regularization map ($\lambda$-map).

The proposed framework is trained end-to-end to optimize reconstruction and regularization jointly, yielding spatially adaptive smoothing. Experiments on the DeepLesion dataset using realistic LoDoPaB-CT simulation show consistent gains over classical TV and FBP+U-Net baselines, achieving significantly better PSNR and SSIM scores. LTV provides an interpretable alternative to black-box CNNs for low-dose CT denoising.

##  Project Structure

The project is organized into modular components for data handling, model definition, and training:

```text
learnable_tv_for_ldct/
├── dataset/             # Data loading and preprocessing scripts
│   ├── dataloader.py    # Custom PyTorch Dataset class
│   └── preprocess.py    # Metadata generation and sorting
├── models/              # Neural Network and Solver architectures
│   ├── lambdanet.py     # U-Net for predicting regularization maps
│   └── solver.py        # Unrolled Primal-Dual (Chambolle-Pock) Solver
├── utils/               # Helper tools
│   ├── config.py        # Configuration and hyperparameters
│   ├── losses.py        # Composite loss functions (MSE, SSIM, TV-Lambda)
│   └── visualizer.py    # Plotting and saving result images
├── train.py             # Main training script
├── test.py              # Inference and evaluation script
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation

```

##  Installation

1. **Clone the repository:**
```bash
git clone https://github.com/itu-biai/learnable_tv_for_ldct.git
cd learnable_tv_for_ldct

```


2. **Install dependencies:**
It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt

```



##  Dataset Preparation

The code is designed to work with **Low-Dose CT (LDCT)** data stored in `.npz` format.
Each `.npz` file must contain the following keys:

* `noisy_clipped_100k`: The noisy input image (normalized).
* `gt_clipped`: The ground truth (clean) image.

Organize your data directory as follows:

```text
medicaldata/
├── train/
│   ├── patient1_slice1.npz
│   └── ...
├── val/
│   ├── patient2_slice1.npz
│   └── ...
└── test/
    ├── patient3_slice1.npz
    └── ...

```

*Note: You can configure the root data path in `utils/config.py`.*

##  Usage

### 1. Training

To train the LTV model (LambdaNet + Unrolled Solver) end-to-end:

```bash
python train.py

```

* The script automatically generates metadata CSVs in the `results/` folder upon the first run.
* Hyperparameters (epochs, batch size, learning rates) are defined in `utils/config.py`.
* Checkpoints are saved to `checkpoints/`.

### 2. Testing & Inference

To evaluate the best trained model on the test set and generate visualizations:

```bash
python test.py

```

* Calculates **PSNR** and **SSIM** metrics on the test set.
* Saves visual comparisons (Noisy vs. LTV vs. GT vs. Difference Map) to the `visuals/` directory.

##  Results

### Quantitative Comparison

The proposed LTV method outperforms classical and deep learning baselines in terms of PSNR and SSIM.

| Method | PSNR (dB) | SSIM |
| --- | --- | --- |
| Noisy Input | 23.04 | 0.704 |
| Classical TV | 27.99 | 0.816 |
| FBP+U-Net [3] | 26.48 | 0.784 |
| LTV (fixed solver) | 29.42 | 0.841 |
| **LTV (ours)** | **30.15** | **0.854** |

### Qualitative Analysis

The framework produces a 5-panel visualization for qualitative analysis:

1. **Noisy Input:** Low-dose simulation.
2. **Lambda Map:** Predicted spatial regularization strength (Learned map).
3. **Output:** Denoised result.
4. **Ground Truth:** Reference image.
5. **Difference Map:** Error visualization (∣GT−Output∣), highlighting preserved details versus noise.

## 🖊️ Citation

If you use this code or methods in your research, please cite our ISBI 2026 paper:

```bibtex
@inproceedings{basak2026learnable,
  title     = {Learnable Total Variation with Lambda Mapping for Low-Dose CT Denoising},
  author    = {Ba{\c{s}}ak, Yusuf Talha and Unal, Mehmet Ozan and Ertas, Metin and Yildirim, Isa},
  booktitle = {2026 IEEE 23rd International Symposium on Biomedical Imaging (ISBI)},
  year      = {2026},
  doi       = {10.1109/ISBI61048.2026.11515960}
}
```

## 📄 License

This project is licensed under the **Creative Commons Attribution–NonCommercial 4.0 International License (CC BY-NC 4.0)**.

You are free to use, share, and adapt this software for **non-commercial research and educational purposes**, provided that appropriate attribution is given to the authors and the source.

**Commercial use is strictly prohibited without prior written permission from the authors.** The authors retain all commercial rights.

See the [LICENSE](LICENSE) file for the full license text.

License details: https://creativecommons.org/licenses/by-nc/4.0/

---

**Contact:** Yusuf Talha Başak - [basaky21@itu.edu.tr](mailto:basaky21@itu.edu.tr)

