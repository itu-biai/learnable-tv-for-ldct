import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from utils.mapping import map_logits_to_lambda_cfg, current_lambda_max, lambda_stats
from models.tv_solver import grad_xy, grad_mag_iso


class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
            self.slice1 = nn.Sequential(*list(vgg.children())[:4])
            self.slice2 = nn.Sequential(*list(vgg.children())[4:9])
            self.slice3 = nn.Sequential(*list(vgg.children())[9:16])
            for param in self.parameters():
                param.requires_grad = False
            self.register_buffer(
                "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            )
            self.register_buffer(
                "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            )
            self.available = True
        except Exception:
            self.available = False
        self.to(device)

    def _normalize(self, x):
        x = (x + 1.0) / 2.0
        x = x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x
        x = (x - self.mean) / self.std
        return x

    def forward(self, x, y):
        if not self.available:
            return F.l1_loss(x, y)
        x_norm = self._normalize(x)
        y_norm = self._normalize(y)
        loss1 = F.l1_loss(self.slice1(x_norm), self.slice1(y_norm))
        loss2 = F.l1_loss(self.slice2(x_norm), self.slice2(y_norm))
        loss3 = F.l1_loss(self.slice3(x_norm), self.slice3(y_norm))
        return 0.2 * loss1 + 0.3 * loss2 + 0.5 * loss3


def ssim_torch(x, y, win_size=11, C1=0.01**2, C2=0.03**2, eps=1e-4):
    pad = win_size // 2
    filt = torch.ones(1, 1, win_size, win_size, device=x.device, dtype=x.dtype) / (
        win_size**2
    )
    mu_x = F.conv2d(x, filt, padding=pad)
    mu_y = F.conv2d(y, filt, padding=pad)
    sigma_x = F.conv2d(x * x, filt, padding=pad) - mu_x * mu_x
    sigma_y = F.conv2d(y * y, filt, padding=pad) - mu_y * mu_y
    sigma_xy = F.conv2d(x * y, filt, padding=pad) - mu_x * mu_y
    sigma_x = torch.clamp(sigma_x, min=0.0)
    sigma_y = torch.clamp(sigma_y, min=0.0)
    denom1 = torch.clamp(mu_x * mu_x + mu_y * mu_y + C1, min=eps)
    denom2 = torch.clamp(sigma_x + sigma_y + C2, min=eps)
    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (denom1 * denom2)
    return torch.clamp(ssim_map.mean(), 0.0, 1.0)


def tv_isotropic_l1(x, e=1e-4):
    dx = F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0), "replicate")
    dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1), "replicate")
    return torch.sqrt(dx * dx + dy * dy + e).mean()


def edge_aware_lambda_loss(x_hat, lam, lam_max):
    edges = grad_xy(x_hat)
    edge_mag = grad_mag_iso(edges).detach()
    edge_mag = (edge_mag - edge_mag.min()) / (edge_mag.max() - edge_mag.min() + 1e-8)
    target_lam = edge_mag * lam_max * 0.8
    return F.l1_loss(lam, target_lam)


def spatial_consistency_loss(lam, kernel_size=3):
    pad = kernel_size // 2
    unfold = F.unfold(lam, kernel_size, padding=pad)
    center_idx = (kernel_size * kernel_size) // 2
    center = unfold[:, center_idx : center_idx + 1, :]
    return (unfold - center).abs().mean()


def proj_symmetric_penalty(x_hat, lam, k_hi=1.2, k_lo=0.8):
    mag_x = grad_mag_iso(grad_xy(x_hat)).detach()
    over = torch.relu(lam - k_hi * mag_x)
    under = torch.relu(k_lo * mag_x - lam)
    return (over.mean(), under.mean(), mag_x)


class LossEngine(nn.Module):
    def __init__(self, cfg, lambdanet, tv_solver, device):
        super().__init__()
        self.cfg, self.lambdanet, self.tv, self.device = (
            cfg,
            lambdanet,
            tv_solver,
            device,
        )
        self.perceptual_loss = PerceptualLoss(device)

    def forward(self, batch, epoch=None):
        y = batch["y"].to(self.device, non_blocking=True)
        x_gt = batch["x_gt"].to(self.device, non_blocking=True)

        z = self.lambdanet(y)
        ep = 0 if epoch is None else epoch
        lam = map_logits_to_lambda_cfg(z, epoch=ep, cfg=self.cfg)
        lam_max_used = current_lambda_max(ep, self.cfg)

        lam = torch.clamp(
            lam,
            min=float(getattr(self.cfg.lambdamap, "lambda_min", 1e-3)),
            max=float(lam_max_used),
        )

        y_mono = y[:, 1:2, ...] if y.size(1) > 1 else y
        out_tv = self.tv(y_mono.float(), lam.float())
        x_hat = out_tv["x_hat"]

        if not torch.isfinite(x_hat).all():
            return {
                "loss_total": torch.tensor(0.0, device=self.device, requires_grad=True)
            }

        w_mse = float(getattr(self.cfg.loss, "w_mse", 1.0))
        w_ssim = float(getattr(self.cfg.loss, "w_ssim", 1.0))
        w_perceptual = float(getattr(self.cfg.loss, "w_perceptual", 0.10))

        mse = F.mse_loss(x_hat, x_gt)
        ssim_val = ssim_torch(x_hat, x_gt)
        L_img = w_mse * mse + w_ssim * (1.0 - ssim_val)

        if w_perceptual > 0:
            L_img = L_img + w_perceptual * self.perceptual_loss(x_hat, x_gt)

        w_ltv = float(getattr(self.cfg.loss, "w_lambda_tv", 1e-3))
        w_var = float(getattr(self.cfg.loss, "w_lambda_variance", 5e-4))
        w_ent = float(getattr(self.cfg.loss, "w_entropy", 0.05))
        w_spatial = float(getattr(self.cfg.loss, "w_spatial_consist", 1e-3))
        w_edge = float(getattr(self.cfg.loss, "w_edge_aware", 5e-4))
        w_align = float(getattr(self.cfg.loss, "w_lambda_align", 5e-4))
        w_proj = float(getattr(self.cfg.loss, "w_proj", 1e-3))

        L_ltv = (w_ltv * tv_isotropic_l1(lam)) if w_ltv != 0 else 0.0
        L_spatial = (
            (w_spatial * spatial_consistency_loss(lam)) if w_spatial != 0 else 0.0
        )
        L_variance = (w_var * -torch.std(lam)) if w_var != 0 else 0.0
        L_edge = (
            (w_edge * edge_aware_lambda_loss(x_hat, lam, lam_max_used))
            if w_edge != 0
            else 0.0
        )

        if w_ent != 0:
            lam_norm = (lam - lam.min()) / (lam.max() - lam.min() + 1e-8)
            lam_norm = torch.clamp(lam_norm, 1e-8, 1.0 - 1e-8)
            L_ent = w_ent * -(lam_norm * torch.log(lam_norm)).mean()
        else:
            L_ent = 0.0

        over_pen, under_pen, mag_x = proj_symmetric_penalty(x_hat, lam)
        L_align = (
            w_align * F.l1_loss(lam, torch.clamp(mag_x, 0.0, lam_max_used))
            if w_align != 0
            else 0.0
        )
        L_proj = w_proj * (over_pen + under_pen) if w_proj != 0 else 0.0

        L_total = (
            L_img + L_ltv + L_spatial + L_variance + L_edge + L_align + L_proj + L_ent
        )

        return {
            "loss_total": L_total,
            "loss_parts": {
                "mse": mse.item(),
                "ssim": ssim_val.item(),
                "L_img": L_img.item() if torch.is_tensor(L_img) else 0,
            },
            "x_hat": x_hat,
            "lam": lam,
            "z": z,
            "solver_params": out_tv,
        }
