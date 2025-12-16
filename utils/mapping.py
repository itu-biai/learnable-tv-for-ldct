import torch
import math


def _safe_clamp01(x, eps):
    return torch.clamp(x, min=eps, max=1.0 - eps)


def _map_logits_to_lambda_core(
    z, lambda_min, lambda_max, temp=1.0, bias=0.0, clamp_eps=1e-4, use_controlled=True
):
    s = (z + 1.0) / 2.0
    s = _safe_clamp01(s, clamp_eps)
    lam = lambda_min + (lambda_max - lambda_min) * s
    return lam


def lambda_max_cosine(epoch, cfg):
    lm = cfg.lambdamap
    lam_init = float(getattr(lm, "lambda_max_init", 0.40))
    lam_final = float(getattr(lm, "lambda_max_final", 1.50))
    e0 = int(getattr(lm, "ramp_start_epoch", 1))
    e1 = int(getattr(lm, "ramp_end_epoch", 15))

    if epoch is None or epoch <= e0:
        return lam_init
    if epoch >= e1:
        return lam_final

    t = (epoch - e0) / max(1, (e1 - e0))
    w = 0.5 - 0.5 * math.cos(math.pi * t)
    return lam_init + w * (lam_final - lam_init)


def map_logits_to_lambda_cfg(z, epoch, cfg):
    lam_min = float(getattr(cfg.lambdamap, "lambda_min", 1e-3))
    lam_max = float(lambda_max_cosine(epoch, cfg))
    clamp_e = float(getattr(cfg.lambdamap, "clamp_eps", 1e-4))

    lam = _map_logits_to_lambda_core(
        z=z,
        lambda_min=lam_min,
        lambda_max=lam_max,
        temp=1.0,
        bias=0.0,
        clamp_eps=clamp_e,
        use_controlled=True,
    )
    return torch.clamp(lam, min=lam_min, max=lam_max)


def lambda_stats(lam):
    t = lam.detach().float().reshape(-1)
    if t.numel() == 0:
        return {}
    t_cpu = t.cpu()
    try:
        q10, q50, q90 = torch.quantile(t_cpu, torch.tensor([0.10, 0.50, 0.90])).tolist()
    except:
        n = t_cpu.numel()
        q10 = t_cpu.kthvalue(max(1, int(0.10 * n))).values.item()
        q50 = t_cpu.kthvalue(max(1, int(0.50 * n))).values.item()
        q90 = t_cpu.kthvalue(max(1, int(0.90 * n))).values.item()
    return {
        "mean": float(t_cpu.mean().item()),
        "std": float(t_cpu.std(unbiased=False).item()),
        "min": float(t_cpu.min().item()),
        "max": float(t_cpu.max().item()),
        "q10": q10,
        "q50": q50,
        "q90": q90,
    }
