import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import numpy as np

# Custom modules
from utils.config import get_config
from dataset.dataloader import create_dataloaders
from models.lambdanet import AdvancedUNet, map_logits_to_lambda
from models.solver import TVSolverCP
from utils.losses import ssim_loss
from utils.visualizer import save_visual_comparison

def run_test():
    # --- 1. Setup ---
    cfg = get_config(exp_id=10) # Must match training ID
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    project_root = Path(cfg.paths.project_root)
    ckpt_path = project_root / 'checkpoints' / f"{cfg.exp_name}_best.pth"
    vis_dir = project_root / 'visuals' / cfg.exp_name
    vis_dir.mkdir(parents=True, exist_ok=True)
    run_dir = project_root / 'results' / cfg.exp_name # To find CSVs

    print(f"Testing Experiment: {cfg.exp_name}")
    print(f"Loading Checkpoint: {ckpt_path}")

    # --- 2. Load Models ---
    lambda_net = AdvancedUNet(in_ch=cfg.model.in_channels, base_ch=cfg.model.base_ch).to(device)
    tv_solver = TVSolverCP(T=cfg.solver.T, learnable=cfg.solver.learnable, sigma_data=cfg.solver.sigma_data).to(device)

    if not ckpt_path.exists():
        print("Checkpoint not found!")
        return

    checkpoint = torch.load(ckpt_path, map_location=device)
    lambda_net.load_state_dict(checkpoint['lambdanet'])
    tv_solver.load_state_dict(checkpoint['tvsolver'])
    
    lambda_net.eval()
    tv_solver.eval()

    # --- 3. Data ---
    # We use the dataloader creator but only need test loader
    loaders = create_dataloaders(cfg, run_dir)
    test_loader = loaders['test']
    
    # Use final lambda max value for testing
    final_lam_max = cfg.lambdamap.lambda_max_final

    # --- 4. Inference Loop ---
    total_psnr = 0.0
    total_ssim = 0.0
    count = 0
    visual_indices = [0, 5, 10, 15, 20] # Indices to save images for

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Testing")):
            y = batch['y'].to(device)
            x_gt = batch['x_gt'].to(device)

            # Iterate over batch items individually to count correctly
            for i in range(y.size(0)):
                y_single = y[i:i+1]
                gt_single = x_gt[i:i+1]

                # Forward
                logits = lambda_net(y_single)
                lam_map = map_logits_to_lambda(
                    logits, 
                    lambda_min=cfg.lambdamap.lambda_min, 
                    lambda_max_current=final_lam_max
                )
                x_hat = tv_solver(y_single, lam_map)

                # Metrics
                mse = F.mse_loss(x_hat, gt_single)
                psnr = 10 * torch.log10(1.0 / (mse + 1e-8))
                ssim_val = 1.0 - ssim_loss(x_hat, gt_single).item()

                total_psnr += psnr.item()
                total_ssim += ssim_val

                # Save Visuals
                if count in visual_indices:
                    save_visual_comparison(
                        y_single, lam_map, x_hat, gt_single,
                        count, vis_dir
                    )
                
                count += 1

    # --- 5. Report ---
    avg_psnr = total_psnr / count
    avg_ssim = total_ssim / count
    
    print("\n" + "="*40)
    print("TEST RESULTS")
    print(f"Avg PSNR: {avg_psnr:.4f} dB")
    print(f"Avg SSIM: {avg_ssim:.4f}")
    print("="*40)

if __name__ == "__main__":
    run_test()
