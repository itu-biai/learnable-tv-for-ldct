import matplotlib.pyplot as plt
import numpy as np


def _to_numpy01(t):
    t = t.detach().float().cpu().clamp(-1, 1)
    t = (t + 1.0) * 0.5
    return t.squeeze(0).numpy()


def save_val_figure(batch, x_hat, lam_or_none, out_path, title):
    noisy = batch["y"][0, 1:2] if batch["y"].size(1) > 1 else batch["y"][0, 0:1]
    gt = batch["x_gt"][0, 0:1]

    n_im = _to_numpy01(noisy)
    x_im = _to_numpy01(x_hat[0, 0:1])
    g_im = _to_numpy01(gt)

    plt.figure(figsize=(12, 3.2))
    plt.suptitle(title)

    plt.subplot(1, 4, 1)
    plt.imshow(n_im, cmap="gray")
    plt.axis("off")
    plt.title("Noisy")
    plt.subplot(1, 4, 2)
    plt.imshow(x_im, cmap="gray")
    plt.axis("off")
    plt.title("Denoised")
    plt.subplot(1, 4, 3)
    plt.imshow(g_im, cmap="gray")
    plt.axis("off")
    plt.title("GT")

    plt.subplot(1, 4, 4)
    if lam_or_none is not None:
        l_im = lam_or_none[0, 0].detach().float().cpu().numpy()
        plt.imshow(l_im)
        plt.title("λ-map")
    else:
        plt.title("λ-map (N/A)")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
