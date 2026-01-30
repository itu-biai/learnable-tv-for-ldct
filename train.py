import sys
import json
import time
import torch
import torch.optim as optim
from pathlib import Path
from tqdm.auto import tqdm
import gc

# Custom modules (We will create these next)
from utils.config import get_config
from utils.common import set_seed, Logger
from dataset.dataloader import create_dataloaders
from models.lambdanet import AdvancedUNet, map_logits_to_lambda
from models.solver import TVSolverCP
from utils.losses import LTVLossEngine

def train_one_epoch(epoch, loader, model_net, model_solver, optimizer, loss_engine, cfg, lam_max, device):
    """
    Executes one training epoch.
    """
    model_net.train()
    # If solver is learnable, train it; otherwise eval mode
    if cfg.solver.learnable:
        model_solver.train()
    else:
        model_solver.eval()

    avg_loss = 0.0
    logs = {}
    
    pbar = tqdm(loader, desc=f"Ep {epoch} [Train]", leave=False)

    for batch in pbar:
        y = batch['y'].to(device)
        x_gt = batch['x_gt'].to(device)

        optimizer.zero_grad()

        # 1. Predict Lambda Map
        logits = model_net(y)
        lam_map = map_logits_to_lambda(
            logits,
            lambda_min=cfg.lambdamap.lambda_min,
            lambda_max_current=lam_max
        )

        # 2. Solve (Unrolled TV)
        x_hat = model_solver(y, lam_map)

        # 3. Compute Loss
        loss, loss_dict = loss_engine(
            x_hat, x_gt, lam_map,
            lam_min=cfg.lambdamap.lambda_min,
            lam_max=lam_max
        )

        loss.backward()
        
        # Gradient Clipping
        torch.nn.utils.clip_grad_norm_(model_net.parameters(), 1.0)
        if cfg.solver.learnable:
            torch.nn.utils.clip_grad_norm_(model_solver.parameters(), 1.0)

        optimizer.step()

        avg_loss += loss.item()
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # Aggregate logs
        for k, v in loss_dict.items():
            logs[k] = logs.get(k, 0.0) + v
            
        # Lambda stats for debugging
        logs['lam_mean'] = logs.get('lam_mean', 0.0) + lam_map.mean().item()

    # Average over batches
    n = max(1, len(loader))
    avg_loss /= n
    for k in logs:
        logs[k] /= n

    return avg_loss, logs

def validate(loader, model_net, model_solver, cfg, lam_max, device):
    """
    Validation loop: Computes PSNR and SSIM.
    """
    model_net.eval()
    model_solver.eval()

    total_psnr, total_ssim = 0.0, 0.0
    from utils.losses import ssim_loss # Helper for validation metric

    with torch.no_grad():
        for batch in loader:
            y = batch['y'].to(device)
            x_gt = batch['x_gt'].to(device)

            logits = model_net(y)
            lam_map = map_logits_to_lambda(
                logits,
                lambda_min=cfg.lambdamap.lambda_min,
                lambda_max_current=lam_max
            )
            x_hat = model_solver(y, lam_map)

            mse = torch.nn.functional.mse_loss(x_hat, x_gt)
            psnr = 10 * torch.log10(1.0 / (mse + 1e-8))
            # Note: ssim_loss returns dissimilarity (1-SSIM), so we convert it back
            ssim_val = 1.0 - ssim_loss(x_hat, x_gt).item()

            total_psnr += psnr.item()
            total_ssim += ssim_val

    n = max(1, len(loader))
    return total_psnr / n, total_ssim / n

def get_current_lambda_max(epoch, total_epochs, cfg):
    """
    Scheduling for Lambda Max (Warmup strategy).
    """
    final_max_val = cfg.lambdamap.lambda_max_final
    warmup_epochs = 1
    ramp_epochs = int(total_epochs * 0.5)

    if epoch < warmup_epochs:
        return cfg.lambdamap.lambda_min
    elif epoch < (warmup_epochs + ramp_epochs):
        progress = (epoch - warmup_epochs) / ramp_epochs
        delta = final_max_val - cfg.lambdamap.lambda_min
        return cfg.lambdamap.lambda_min + progress * delta
    else:
        return final_max_val

def main():
    # --- 1. Setup & Config ---
    cfg = get_config(exp_id=10) # Set your Experiment ID here
    set_seed(cfg.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Output Directories
    project_root = Path(cfg.paths.project_root)
    run_dir = project_root / 'results' / cfg.exp_name
    ckpt_dir = project_root / 'checkpoints'
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    # Save Config
    with open(run_dir / "config.json", "w") as f:
        # Helper to convert SimpleNamespace to dict
        json.dump(vars(cfg), f, indent=4, default=lambda o: o.__dict__)

    # --- 2. Data ---
    loaders = create_dataloaders(cfg, run_dir)

    # --- 3. Models ---
    lambda_net = AdvancedUNet(in_ch=cfg.model.in_channels, base_ch=cfg.model.base_ch).to(device)
    tv_solver = TVSolverCP(T=cfg.solver.T, learnable=cfg.solver.learnable, sigma_data=cfg.solver.sigma_data).to(device)

    # --- 4. Optimizer & Loss ---
    loss_engine = LTVLossEngine(cfg).to(device)
    
    params = [{'params': lambda_net.parameters(), 'lr': cfg.optim.lr_lambda}]
    if cfg.solver.learnable:
        params.append({'params': tv_solver.parameters(), 'lr': cfg.optim.lr_solver})
    
    optimizer = optim.Adam(params)

    # --- 5. Training Loop ---
    print(f"Starting Training: {cfg.exp_name}")
    best_ssim = -1.0
    
    for epoch in range(1, cfg.optim.epochs + 1):
        # Calculate current lambda max (scheduling)
        lam_max = get_current_lambda_max(epoch, cfg.optim.epochs, cfg)
        
        # Train
        train_loss, train_logs = train_one_epoch(
            epoch, loaders['train'], lambda_net, tv_solver, optimizer, loss_engine, cfg, lam_max, device
        )
        
        # Validate
        val_psnr, val_ssim = validate(
            loaders['val'], lambda_net, tv_solver, cfg, lam_max, device
        )

        print(f"Ep {epoch} | Loss: {train_loss:.4f} | Val PSNR: {val_psnr:.2f} | SSIM: {val_ssim:.4f}")

        # Save Checkpoint
        if val_ssim > best_ssim:
            best_ssim = val_ssim
            torch.save({
                'epoch': epoch,
                'lambdanet': lambda_net.state_dict(),
                'tvsolver': tv_solver.state_dict(),
                'best_ssim': best_ssim
            }, ckpt_dir / f"{cfg.exp_name}_best.pth")
            print(f"--> Best Model Saved (SSIM: {best_ssim:.4f})")

    print("Training Completed.")

if __name__ == "__main__":
    main()
