import torch
import torch.nn as nn
import torch.nn.functional as F

def ssim_loss(x, y, C1=0.01**2, C2=0.03**2):
    """
    Differentiable SSIM loss with 11x11 window.
    Returns: SSIM Index (Higher is better, so 1-SSIM is used for loss).
    """
    win_size = 11
    pad = win_size // 2

    mu_x = F.avg_pool2d(x, win_size, 1, pad)
    mu_y = F.avg_pool2d(y, win_size, 1, pad)

    sigma_x  = F.avg_pool2d(x**2, win_size, 1, pad) - mu_x**2
    sigma_y  = F.avg_pool2d(y**2, win_size, 1, pad) - mu_y**2
    sigma_xy = F.avg_pool2d(x*y,  win_size, 1, pad) - mu_x * mu_y

    ssim_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    ssim_d = (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2)
    
    # We return the mean SSIM value directly.
    # The loss function will do (1 - ssim).
    return torch.mean(ssim_n / (ssim_d + 1e-8))

def tv_regularization(lam_map):
    """
    Spatial smoothness regularization for lambda-map.
    Calculates Total Variation of the map itself.
    """
    dx = torch.abs(lam_map[:, :, :, 1:] - lam_map[:, :, :, :-1])
    dy = torch.abs(lam_map[:, :, 1:, :] - lam_map[:, :, :-1, :])
    return torch.mean(dx) + torch.mean(dy)

class LTVLossEngine(nn.Module):
    """
    The composite loss function defined in the ISBI paper.
    Combines MSE, SSIM, TV(Lambda), and Distributional Regularization.
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        # Flags
        self.use_ssim     = cfg.loss.use_ssim
        self.use_tv_lambda= cfg.loss.use_tv_lambda
        self.use_dist     = cfg.loss.use_dist
        self.use_align    = cfg.loss.use_align

    def forward(self, x_hat, x_gt, lam_map, lam_min, lam_max):
        total_loss = 0.0
        logs = {}

        # 1. Image Fidelity (MSE)
        if self.cfg.loss.w_mse > 0:
            l_mse = F.mse_loss(x_hat, x_gt)
            total_loss += self.cfg.loss.w_mse * l_mse
            logs["mse"] = float(l_mse.detach().item())

        # 2. Image Fidelity (SSIM)
        if self.use_ssim and self.cfg.loss.w_ssim > 0:
            # ssim_loss returns similarity, so we minimize (1 - ssim)
            val_ssim = ssim_loss(x_hat, x_gt)
            l_ssim = 1.0 - val_ssim
            total_loss += self.cfg.loss.w_ssim * l_ssim
            logs["ssim_loss"] = float(l_ssim.detach().item())

        # 3. Regularization: TV(Lambda) - Spatial Smoothness
        if self.use_tv_lambda and self.cfg.loss.w_tv_lambda > 0:
            l_tv = tv_regularization(lam_map)
            total_loss += self.cfg.loss.w_tv_lambda * l_tv
            logs["tv_lambda"] = float(l_tv.detach().item())

        # 4. Regularization: Distributional (Variance)
        # Prevents lambda map from collapsing to a single value.
        if self.use_dist and self.cfg.loss.w_dist > 0:
            l_var = -torch.std(lam_map) # Maximize std -> Minimize negative std
            total_loss += self.cfg.loss.w_dist * l_var
            logs["dist_var"] = float(l_var.detach().item())

        return total_loss, logs
