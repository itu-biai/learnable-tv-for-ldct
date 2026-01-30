import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from pathlib import Path
from .preprocess import create_sorted_csv # Import helper from sibling file

class CTDataset2D(Dataset):
    """
    Standard 2D Dataset for Low-Dose CT Denoising.
    Reads .npz files containing 'noisy' and 'gt' images.
    """
    def __init__(self, csv_path, phase='train'):
        self.phase = phase
        self.meta_data = pd.read_csv(csv_path)
        
        # Keys specific to your .npz structure
        self.key_noisy = 'noisy_clipped_100k' # Based on your Data Inspector results
        self.key_gt = 'gt_clipped'

    def __len__(self):
        return len(self.meta_data)

    def load_slice(self, idx):
        """Loads a single slice from disk."""
        filepath = self.meta_data.iloc[idx]['filepath']
        try:
            with np.load(filepath, allow_pickle=True) as data:
                # Convert float64 -> float32 for efficiency
                noisy = data[self.key_noisy].astype(np.float32)
                
                if self.key_gt in data:
                    gt = data[self.key_gt].astype(np.float32)
                else:
                    gt = None
                return noisy, gt
        except Exception as e:
            print(f"❌ Error reading file: {filepath} -> {e}")
            # Return black image on error to prevent crash
            return np.zeros((512, 512), dtype=np.float32), np.zeros((512, 512), dtype=np.float32)

    def __getitem__(self, idx):
        # 1. Get Metadata
        row = self.meta_data.iloc[idx]

        # 2. Load Data
        noisy, gt = self.load_slice(idx)

        # 3. Safety Clip (Ensure [0, 1] range)
        noisy = np.clip(noisy, 0, 1)
        if gt is not None:
            gt = np.clip(gt, 0, 1)
        else:
            gt = np.zeros_like(noisy)

        # 4. To Tensor (Add Channel Dimension: [1, H, W])
        noisy_t = torch.from_numpy(noisy).unsqueeze(0)
        gt_t = torch.from_numpy(gt).unsqueeze(0)

        return {
            'y': noisy_t,          # Input
            'x_gt': gt_t,          # Target
            'patient_id': str(row['patient_id']),
            'slice_id': str(row['slice_id']),
            'filepath': row['filepath']
        }

def create_dataloaders(cfg, run_dir):
    """
    Creates Train/Val/Test dataloaders. 
    Automatically generates CSV files if they don't exist.
    """
    data_root = Path(cfg.paths.data_root)
    run_dir = Path(run_dir)
    
    # Define CSV paths
    train_csv = run_dir / 'train_meta.csv'
    val_csv   = run_dir / 'val_meta.csv'
    test_csv  = run_dir / 'test_meta.csv'

    # Auto-generate CSVs if missing
    if not train_csv.exists():
        print("⚡ CSVs not found. Generating metadata...")
        create_sorted_csv(data_root / 'train', train_csv, "TRAIN")
        create_sorted_csv(data_root / 'val',   val_csv,   "VAL")
        create_sorted_csv(data_root / 'test',  test_csv,  "TEST")

    # Instantiate Datasets
    ds_train = CTDataset2D(train_csv, phase='train')
    ds_val   = CTDataset2D(val_csv,   phase='val')
    ds_test  = CTDataset2D(test_csv,  phase='test')

    print(f"📊 Dataset Sizes: Train={len(ds_train)} | Val={len(ds_val)} | Test={len(ds_test)}")

    # Loader Settings
    loader_args = dict(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    dataloaders = {
        'train': DataLoader(ds_train, shuffle=True,  **loader_args),
        'val':   DataLoader(ds_val,   shuffle=False, **loader_args),
        'test':  DataLoader(ds_test,  shuffle=False, **loader_args)
    }

    return dataloaders
