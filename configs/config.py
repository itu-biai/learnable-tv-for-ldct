import json
from copy import deepcopy
from types import SimpleNamespace as NS
from pathlib import Path


def _ns(obj):
    return obj if isinstance(obj, NS) else NS(**obj)


def _ensure(parent, name, default=None):
    if not hasattr(parent, name) or getattr(parent, name) is None:
        setattr(parent, name, _ns(default or {}))
    return getattr(parent, name)


def get_default_config():
    cfg = NS()

    _ensure(cfg, "phase", {})
    opt = _ensure(cfg, "optim")
    data = _ensure(cfg, "data")
    lmap = _ensure(cfg, "lambdamap")
    solv = _ensure(cfg, "solver")
    loss = _ensure(cfg, "loss")
    evals = _ensure(cfg, "eval")
    sched = _ensure(cfg, "sched")
    model = _ensure(cfg, "model")

    cfg.phase = "JOINT"

    model.lambdanet = _ns({})
    model.lambdanet.base_ch = 64
    model.lambdanet.depth = 4
    model.lambdanet.use_attention = True
    model.lambdanet.use_multiscale = True

    opt.epochs = 80
    opt.base_lr_lambda = 2e-4
    opt.base_lr_unet = 2e-4
    opt.base_lr_tv = 1e-5
    opt.weight_decay = 1e-5
    opt.amp = "off"
    opt.grad_clip = 3.0
    opt.early_stop_patience = 15

    data.use_2_5d = False
    data.batch_size = 8
    data.num_workers = 4
    data.pin_memory = True
    data.sigma_data = 0.25
    data.normalize_mode = "-1_1"
    data.min_edge_ratio = 0.05
    data.min_std = 0.02
    data.max_resample = 4

    lmap.lambda_min = 0.001
    lmap.lambda_max_init = 0.40
    lmap.lambda_max_final = 1.50
    lmap.ramp_start_epoch = 1
    lmap.ramp_end_epoch = 15
    lmap.map_temp = 2.0
    lmap.map_bias = 0.0
    lmap.clamp_eps = 1e-4
    lmap.use_controlled_mapping = True
    lmap.init_gain = 1.5
    lmap.init_bias = 0.2

    solv.T = 20
    solv.tau = 0.70
    solv.sigma_d = 0.70
    solv.theta = 1.0
    solv.learn_steps = True
    solv.force_fp32 = True

    loss.w_mse = 1.0
    loss.w_ssim = 1.0
    loss.w_perceptual = 0.10
    loss.w_lambda_tv = 1e-3
    loss.w_lambda_variance = 5e-4
    loss.w_entropy = 0.05
    loss.w_auglag = 0.0
    loss.w_proj = 1e-3
    loss.w_smooth = 0.0
    loss.w_spatial_consist = 1e-3
    loss.w_edge_aware = 5e-4
    loss.target_lambda_mean = 0.0
    loss.w_lambda_align = 5e-4

    evals.save_viz = True
    evals.psnr_mode = "gtminmax"
    evals.force_tanh = True
    evals.max_eval_batches = None

    sched.type = "plateau"
    sched.mode = "max"
    sched.factor = 0.5
    sched.patience = 5
    sched.threshold = 1e-4
    sched.warmup_epochs = 3

    return cfg
