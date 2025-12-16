import numpy as np
import random
from scipy.signal import convolve2d


def _nan_to_num(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _normalize_0_1(arr):
    arr = np.asarray(arr, dtype=np.float32)
    amin, amax = float(np.nanmin(arr)), float(np.nanmax(arr))
    lo, hi = np.nanpercentile(arr, [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = amin, (amax if amax > amin else amin + 1.0)
    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / max(1e-12, (hi - lo))
    return _nan_to_num(arr.astype(np.float32))


def _normalize_minus1_1(arr):
    arr = np.asarray(arr, dtype=np.float32)
    arr = arr * 2.0 - 1.0
    return arr.astype(np.float32)


def _normalize(arr, mode="-1_1"):
    if mode == "0_1":
        return _normalize_0_1(arr)
    return _normalize_minus1_1(arr)


def _augment_hw(arr, rng):
    if rng.random() < 0.5:
        arr = np.flip(arr, axis=1)
    if rng.random() < 0.5:
        arr = np.flip(arr, axis=0)
    k = rng.randint(0, 3)
    if k:
        arr = np.rot90(arr, k=k)
    return arr.copy()


def _sobel_grad_mag(a):
    a = np.asarray(a, dtype=np.float32)
    kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)
    gx = convolve2d(a, kx, mode="same", boundary="symm")
    gy = convolve2d(a, ky, mode="same", boundary="symm")
    return np.sqrt(gx * gx + gy * gy)


def _edge_ratio(a, thresh=0.05):
    gmag = _sobel_grad_mag(a)
    if not np.isfinite(gmag).any():
        return 0.0
    m = float(np.nanmedian(gmag))
    if m <= 0:
        m = float(np.nanmean(gmag)) + 1e-6
    mask = gmag > max(thresh, 0.25 * m)
    return float(mask.mean())
