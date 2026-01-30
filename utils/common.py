import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from datetime import datetime

def set_seed(seed=42):
    """
    Locks all random seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    cudnn.deterministic = True
    cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"🔒 Random Seed Locked: {seed}")

class Logger:
    """
    Writes logs to both console and a file.
    """
    def __init__(self, log_path):
        self.log_path = log_path
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        
        with open(self.log_path, "a") as f:
            f.write(f"\n{'='*60}\nLog Started: {datetime.now()}\n{'='*60}\n")

    def log(self, message):
        print(message)
        with open(self.log_path, "a") as f:
            f.write(f"{message}\n")
