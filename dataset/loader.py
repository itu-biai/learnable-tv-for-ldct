import csv
import random
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from .transforms import _nan_to_num, _normalize, _edge_ratio, _augment_hw


class NpzCTDenoiseDataset(Dataset):
    def __init__(self, pairs_csv, phase, seed=42, cfg=None):
        self.rows = []
        if Path(pairs_csv).exists():
            with open(pairs_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    self.rows.append(r)

        self.phase = phase
        self.rng = random.Random(seed)
        self.noisy_key = "noisy_clipped_100k.npy"
        self.clean_key = "gt_clipped.npy"

        self.normalize_mode = "-1_1"
        self.min_edge_ratio = 0.0
        self.min_std = 0.0
        self.max_resample = 0

        if cfg is not None and hasattr(cfg, "data"):
            dm = getattr(cfg.data, "normalize_mode", None)
            if dm in ("-1_1", "0_1"):
                self.normalize_mode = dm
            self.min_edge_ratio = float(
                getattr(cfg.data, "min_edge_ratio", 0.05 if phase == "train" else 0.0)
            )
            self.min_std = float(
                getattr(cfg.data, "min_std", 0.02 if phase == "train" else 0.0)
            )
            self.max_resample = int(
                getattr(cfg.data, "max_resample", 4 if phase == "train" else 0)
            )

    def __len__(self):
        return len(self.rows)

    def _load_pair(self, idx):
        r = self.rows[idx]
        npz_path = Path(r["filepath"])
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                noisy_arr = data[self.noisy_key]
                clean_arr = data[self.clean_key]
        except Exception:
            raise IOError(f"Read error: {npz_path}")
        return noisy_arr, clean_arr, r

    def __getitem__(self, idx):
        trials = 0
        while True:
            noisy_arr, clean_arr, meta = self._load_pair(idx)
            noisy_arr = _nan_to_num(noisy_arr)
            clean_arr = _nan_to_num(clean_arr)
            noisy_norm = _normalize(noisy_arr, self.normalize_mode)
            clean_norm = _normalize(clean_arr, self.normalize_mode)

            if self.phase == "train" and (self.min_edge_ratio > 0 or self.min_std > 0):
                er = _edge_ratio(noisy_norm) if self.min_edge_ratio > 0 else 1.0
                sd = float(np.std(noisy_norm))
                ok = (er >= self.min_edge_ratio) and (sd >= self.min_std)
                if not ok and trials < self.max_resample:
                    idx = self.rng.randrange(0, len(self.rows))
                    trials += 1
                    continue
            break

        if self.phase == "train":
            s = self.rng.random()
            aug_rng_n = random.Random(s)
            aug_rng_c = random.Random(s)
            noisy_norm = _augment_hw(noisy_norm, aug_rng_n)
            clean_norm = _augment_hw(clean_norm, aug_rng_c)

        y = np.expand_dims(noisy_norm, axis=(0))
        x_gt = np.expand_dims(clean_norm, axis=(0))

        return {
            "y": torch.from_numpy(np.ascontiguousarray(y)).to(torch.float32),
            "x_gt": torch.from_numpy(np.ascontiguousarray(x_gt)).to(torch.float32),
            "patient": meta.get("patient", ""),
            "slice_id": meta.get("slice_id", ""),
            "filepath": meta.get("filepath", ""),
        }


def _worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loaders(cfg, run_dir, seed=42):
    bs = int(getattr(cfg.data, "batch_size", 8))
    nw = int(getattr(cfg.data, "num_workers", 4))

    train_csv = Path(run_dir) / "pairs_train.csv"
    val_csv = Path(run_dir) / "pairs_val.csv"
    test_csv = Path(run_dir) / "pairs_test.csv"

    ds_train = NpzCTDenoiseDataset(train_csv, phase="train", seed=seed, cfg=cfg)
    ds_val = NpzCTDenoiseDataset(val_csv, phase="val", seed=seed + 1, cfg=cfg)
    ds_test = NpzCTDenoiseDataset(test_csv, phase="test", seed=seed + 2, cfg=cfg)

    gen = torch.Generator()
    gen.manual_seed(seed)

    kwargs = {
        "num_workers": nw,
        "pin_memory": getattr(cfg.data, "pin_memory", True)
        and torch.cuda.is_available(),
        "worker_init_fn": _worker_init_fn,
        "persistent_workers": (nw > 0),
        "generator": gen,
    }

    dl_train = DataLoader(ds_train, batch_size=bs, shuffle=True, **kwargs)
    dl_val = DataLoader(ds_val, batch_size=bs, shuffle=False, **kwargs)
    dl_test = DataLoader(ds_test, batch_size=bs, shuffle=False, **kwargs)

    return {"train": dl_train, "val": dl_val, "test": dl_test}
