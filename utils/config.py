from types import SimpleNamespace as NS
from pathlib import Path

def get_config(exp_id):
    """
    Returns the configuration object for a specific experiment ID.
    """
    cfg = NS()
    cfg.seed = 42
    
    # --- Paths ---
    # Update this path to where you want to save outputs
    cfg.paths = NS()
    cfg.paths.project_root = "./ISBI_LTV_Experiments" 
    cfg.paths.data_root = "./medicaldata"

    # --- Model (2D) ---
    cfg.model = NS()
    cfg.model.in_channels = 1
    cfg.model.base_ch = 64
    cfg.model.depth = 4

    # --- Data ---
    cfg.data = NS()
    cfg.data.batch_size = 8
    cfg.data.num_workers = 2 # Set to 0 if debugging

    # --- Lambda Map ---
    cfg.lambdamap = NS()
    cfg.lambdamap.lambda_min = 0.01
    cfg.lambdamap.lambda_max_final = 5.0

    # --- Solver (Primal-Dual) ---
    cfg.solver = NS()
    cfg.solver.T = 20
    cfg.solver.learnable = True     # Learnable tau, sigma, theta
    cfg.solver.theta_init = 1.0
    cfg.solver.sigma_data = 0.15    # Data fidelity weight

    # --- Optimizer ---
    cfg.optim = NS()
    cfg.optim.epochs = 50
    cfg.optim.lr_lambda = 5e-4
    cfg.optim.lr_solver = 5e-4

    # --- Loss Weights & Flags ---
    cfg.loss = NS()
    cfg.loss.use_ssim = True
    cfg.loss.use_tv_lambda = False
    cfg.loss.use_align = False
    cfg.loss.use_dist = False

    cfg.loss.w_mse = 1.0
    cfg.loss.w_ssim = 1.0
    cfg.loss.w_tv_lambda = 1e-4
    cfg.loss.w_align = 0.5
    cfg.loss.w_dist = 1e-3

    # --- Experiment Switch ---
    cfg.exp_name = f"Exp{exp_id}_ActiveTV_2D"

    # Define specific experiment settings
    if exp_id == 1:
        cfg.exp_name = "Exp1_ActiveTV_AllLosses"
        cfg.loss.use_tv_lambda = True
        cfg.loss.use_align = True
        cfg.loss.use_dist = True
    elif exp_id == 10: # The main experiment from your paper
        cfg.exp_name = "Exp10_ActiveTV_Smooth_Dist"
        cfg.loss.use_tv_lambda = True
        cfg.loss.use_dist = True
    # Add other IDs as needed...

    return cfg
