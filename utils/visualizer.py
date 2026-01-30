import matplotlib.pyplot as plt
import numpy as np

def save_visual_comparison(y_stack, lam_map, x_hat, x_gt, idx, save_dir):
    """
    Saves a 5-panel figure: Noisy | Lambda Map | Output | GT | Difference Map
    """
    # Tensor -> Numpy (CPU)
    img_noisy = y_stack[0, 0, :, :].cpu().numpy()
    img_lam   = lam_map[0, 0, :, :].cpu().numpy()
    img_out   = x_hat[0, 0, :, :].cpu().numpy()
    img_gt    = x_gt[0, 0, :, :].cpu().numpy()

    # Difference Map (|GT - Output|)
    img_diff = np.abs(img_gt - img_out)

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    # 1. Noisy Input
    axes[0].imshow(img_noisy, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title(f"Noisy Input (ID: {idx})")
    axes[0].axis('off')

    # 2. Lambda Map
    im = axes[1].imshow(img_lam, cmap='inferno')
    axes[1].set_title(f"Lambda Map\nMin:{img_lam.min():.2f} Max:{img_lam.max():.2f}")
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # 3. Denoised Output (LTV)
    axes[2].imshow(img_out, cmap='gray', vmin=0, vmax=1)
    axes[2].set_title("LTV Output")
    axes[2].axis('off')

    # 4. Ground Truth
    axes[3].imshow(img_gt, cmap='gray', vmin=0, vmax=1)
    axes[3].set_title("Ground Truth")
    axes[3].axis('off')

    # 5. Difference Map
    im_diff = axes[4].imshow(img_diff, cmap='hot', vmin=0, vmax=0.1)
    axes[4].set_title("Difference (|GT - Out|)")
    axes[4].axis('off')
    plt.colorbar(im_diff, ax=axes[4], fraction=0.046, pad=0.04)

    plt.tight_layout()
    save_path = save_dir / f"result_img_{idx:03d}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
