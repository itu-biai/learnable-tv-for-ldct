import torch
import torch.nn as nn
import torch.nn.functional as F
import math

_EPS = 1e-4


def grad_xy(x):
    dx = F.pad(x[:, :, :, 1:] - x[:, :, :, :-1], (0, 1, 0, 0), mode="replicate")
    dy = F.pad(x[:, :, 1:, :] - x[:, :, :-1, :], (0, 0, 0, 1), mode="replicate")
    return torch.cat([dx, dy], dim=1)


def div_xy(p):
    px, py = p[:, 0:1, ...], p[:, 1:2, ...]
    dx = px - F.pad(px[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
    dy = py - F.pad(py[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")
    return dx + dy


def grad_mag_iso(p):
    return torch.sqrt(p[:, 0:1] ** 2 + p[:, 1:2] ** 2 + _EPS)


def project_onto_l2_ball(p, lam):
    mag = grad_mag_iso(p)
    denom = torch.clamp(mag, min=_EPS)
    scale = torch.clamp(lam / denom, max=1.0)
    p = p * scale
    return torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)


def _mono_center(y):
    if y.size(1) == 1:
        return y
    if y.size(1) == 3:
        return y[:, 1:2, ...]
    return y.mean(dim=1, keepdim=True)


class LearnableSteps(nn.Module):
    def __init__(self, tau, sigma_d, theta):
        super().__init__()
        self._tau_raw = nn.Parameter(torch.tensor(math.log(math.exp(tau) - 1.0)))
        self._sigma_raw = nn.Parameter(torch.tensor(math.log(math.exp(sigma_d) - 1.0)))
        self._theta_raw = nn.Parameter(
            torch.tensor(math.log(math.exp(theta - 0.5) - 1.0))
        )
        self.softplus = nn.Softplus()

    def forward(self):
        tau = self.softplus(self._tau_raw).clamp(0.01, 1.0)
        sigma = self.softplus(self._sigma_raw).clamp(0.01, 1.0)
        theta = self.softplus(self._theta_raw).clamp(0.0, 1.0) + 0.5
        return tau, sigma, theta


class TVDenoiseUnrolled(nn.Module):
    def __init__(
        self,
        T,
        tau,
        sigma_d,
        theta,
        learn_steps=False,
        sigma_data=0.05,
        force_fp32=True,
    ):
        super().__init__()
        self.T = int(T)
        self.learn_steps = bool(learn_steps)
        self.force_fp32 = bool(force_fp32)

        sigma_data = max(1e-3, float(sigma_data))
        self.register_buffer(
            "sigma_data", torch.tensor(sigma_data, dtype=torch.float32)
        )

        if self.learn_steps:
            self.steps = LearnableSteps(tau, sigma_d, theta)
        else:
            self.register_buffer("tau", torch.tensor(float(tau), dtype=torch.float32))
            self.register_buffer(
                "sigma_d", torch.tensor(float(sigma_d), dtype=torch.float32)
            )
            self.register_buffer(
                "theta", torch.tensor(float(theta), dtype=torch.float32)
            )

    def learnable_parameters(self):
        return (
            self.steps.parameters()
            if self.learn_steps and hasattr(self, "steps")
            else []
        )

    def step_params(self):
        if self.learn_steps:
            with torch.no_grad():
                tau, sigma, theta = self.steps()
            return {
                "tau": float(tau.item()),
                "sigma_d": float(sigma.item()),
                "theta": float(theta.item()),
            }
        return {
            "tau": float(self.tau.item()),
            "sigma_d": float(self.sigma_d.item()),
            "theta": float(self.theta.item()),
        }

    @staticmethod
    def _stability_guard(tau, sigma, Knorm_sqr=8.0):
        prod = tau * sigma * Knorm_sqr
        if torch.any(prod >= 4.5):
            scale = 4.4 / torch.max(prod, torch.tensor(1e-3, device=prod.device))
            tau = tau * scale
            sigma = sigma * scale
        return tau, sigma

    def forward(self, y, lam, x0=None, return_intermediates=False):
        y_mono = _mono_center(y).float()
        lam = lam.to(dtype=torch.float32).clamp(min=0.0)
        device = y_mono.device
        B, _, H, W = y_mono.shape

        x = (y_mono.clone() if x0 is None else x0.clone()).float()
        p = torch.zeros((B, 2, H, W), dtype=torch.float32, device=device)

        if self.learn_steps:
            tau, sigma_d, theta = self.steps()
            tau, sigma_d = self._stability_guard(tau, sigma_d)
        else:
            tau, sigma_d, theta = self.tau, self.sigma_d, self.theta

        tau_f = float(tau.item()) if torch.is_tensor(tau) else float(tau)
        sigma_f = float(sigma_d.item()) if torch.is_tensor(sigma_d) else float(sigma_d)
        theta_f = float(theta.item()) if torch.is_tensor(theta) else float(theta)

        sigma_data_safe = max(1e-3, self.sigma_data.item())
        data_weight = 1.0 / sigma_data_safe

        traj_x, traj_l2res, traj_pnorm = [], [], []

        for t in range(self.T):
            x_bar = x if t == 0 else x + theta_f * (x - x_prev)

            g = grad_xy(x_bar)
            p = p + sigma_f * g
            p = project_onto_l2_ball(p, lam)

            x_prev = x
            denom = 1.0 + tau_f * data_weight
            numerator = x + tau_f * div_xy(p) + tau_f * data_weight * y_mono
            x = numerator / denom

            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clamp(-2.0, 2.0)
            p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)

            if return_intermediates:
                if t in (0, self.T // 2, self.T - 1):
                    traj_x.append(x.detach().clone())
                if t == self.T - 1 or (t % 2 == 0):
                    traj_l2res.append(torch.mean((x - y_mono) ** 2).sqrt().item())
                    traj_pnorm.append(torch.mean(grad_mag_iso(p)).item())

        out = {
            "x_hat": x,
            "tau": tau_f,
            "sigma_d": sigma_f,
            "theta": theta_f,
            "sigma_data": sigma_data_safe,
            "traj_l2res": traj_l2res,
            "traj_pnorm": traj_pnorm,
        }
        if return_intermediates:
            out["traj_x"] = traj_x
        return out
