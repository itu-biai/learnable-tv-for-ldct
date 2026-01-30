import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# --- Differential Operators ---
def grad_xy(u):
    """Finite difference gradient operator."""
    dx = u[:, :, :, 1:] - u[:, :, :, :-1]
    dy = u[:, :, 1:, :] - u[:, :, :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0), mode='replicate')
    dy = F.pad(dy, (0, 0, 0, 1), mode='replicate')
    return torch.cat([dx, dy], dim=1)

def div_xy(p):
    """Divergence operator (negative adjoint of gradient)."""
    p_x = p[:, 0:1]
    p_y = p[:, 1:2]

    dx = torch.zeros_like(p_x)
    dy = torch.zeros_like(p_y)

    dx[..., 1:] = p_x[..., 1:] - p_x[..., :-1]
    dx[..., 0]  = p_x[..., 0]

    dy[..., 1:, :] = p_y[..., 1:, :] - p_y[..., :-1, :]
    dy[..., 0, :]  = p_y[..., 0, :]

    return dx + dy

class TVSolverCP(nn.Module):
    """
    Learnable Total Variation Solver using Unrolled Chambolle-Pock Algorithm.
    It solves the denoising problem:
    min_x ||x - y||^2 + || lambda * grad(x) ||_1

    The solver iterations are unrolled T times.
    Parameters (tau, sigma, theta) can be learnable or fixed.
    """
    def __init__(self, T=20, learnable=True, sigma_data=0.01):
        super().__init__()
        self.T = T
        self.learnable = learnable
        # w_data = 1 / sigma_data (Controls data fidelity strength)
        self.w_data = 1.0 / float(sigma_data) 

        # --- Initialize Parameters ---
        tau_init   = 0.1
        sigma_init = 1.0
        theta_init = 1.0

        if learnable:
            # We use logits to ensure parameters stay positive via Softplus
            self.tau_logits = nn.Parameter(
                torch.full((T,), math.log(math.exp(tau_init) - 1.0))
            )
            self.sigma_logits = nn.Parameter(
                torch.full((T,), math.log(math.exp(sigma_init) - 1.0))
            )
            self.theta_logits = nn.Parameter(
                torch.full((T,), math.log(math.exp(theta_init) - 1.0))
            )
        else:
            self.register_buffer("tau_fixed",   torch.tensor(tau_init))
            self.register_buffer("sigma_fixed", torch.tensor(sigma_init))
            self.register_buffer("theta_fixed", torch.tensor(theta_init))

    def get_params(self, t):
        """Returns clamped parameters for iteration t."""
        if self.learnable:
            # Clamp for numerical stability during training
            tau   = torch.clamp(F.softplus(self.tau_logits[t])   + 1e-6, 1e-4, 0.5)
            sigma = torch.clamp(F.softplus(self.sigma_logits[t]) + 1e-6, 1e-4, 2.0)
            theta = torch.clamp(F.softplus(self.theta_logits[t]), 0.0, 1.95)
        else:
            tau   = self.tau_fixed
            sigma = self.sigma_fixed
            theta = self.theta_fixed
        return tau, sigma, theta

    def forward(self, y, lam_map):
        """
        Unrolled Primal-Dual Iterations.
        y: Noisy Input Image (Observation)
        lam_map: Spatially varying regularization map from LambdaNet
        """
        x = y.clone()
        x_old = x.clone()
        
        # Dual variable (gradient field)
        p = torch.zeros(
            y.shape[0], 2, y.shape[2], y.shape[3],
            device=y.device
        )

        for t in range(self.T):
            tau, sigma, theta = self.get_params(t)

            # 1. Relaxation (Momentum-like step)
            x_bar = x + theta * (x - x_old)

            # 2. Dual Update (Gradient Ascent)
            p = p + sigma * grad_xy(x_bar)

            # 3. Projection onto Lambda-Ball (Proximal Operator for L1 norm)
            # This is where the spatial lambda map affects the regularization.
            norm_p = torch.sqrt(p[:, 0:1]**2 + p[:, 1:2]**2 + 1e-8)
            scale = torch.clamp(norm_p / (lam_map + 1e-8), min=1.0)
            p = p / scale

            # 4. Primal Update (Gradient Descent with Data Fidelity)
            x_old = x
            div_p = div_xy(p)
            # Proximal operator for L2 data fidelity:
            x = (x + tau * div_p + tau * self.w_data * y) / (1.0 + tau * self.w_data)

        return x
