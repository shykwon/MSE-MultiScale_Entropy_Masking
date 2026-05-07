"""Coarse-graining and local sample-entropy utilities."""
from __future__ import annotations

import numpy as np
from antropy import sample_entropy


def coarse_grain(x: np.ndarray, scale: int) -> np.ndarray:
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    if scale == 1:
        return x.astype(np.float64, copy=False)
    T = len(x)
    n = T // scale
    if n == 0:
        return np.empty(0, dtype=np.float64)
    return x[: n * scale].reshape(n, scale).mean(axis=1)


def local_sampen(
    x: np.ndarray,
    window: int,
    m: int = 2,
    r_factor: float = 0.2,
) -> np.ndarray:
    T = len(x)
    out = np.full(T, np.nan, dtype=np.float64)
    if T == 0:
        return out
    half = window // 2
    if T < window:
        std = float(np.std(x))
        if std < 1e-8:
            out[:] = 0.0
        else:
            try:
                out[:] = float(sample_entropy(x, order=m))
            except Exception:
                out[:] = 0.0
        return out

    for i in range(half, T - half):
        seg = x[i - half : i + half]
        std = float(np.std(seg))
        if std < 1e-8:
            out[i] = 0.0
            continue
        try:
            out[i] = float(sample_entropy(seg, order=m))
        except Exception:
            out[i] = 0.0
    out[:half] = out[half]
    out[T - half :] = out[T - half - 1]
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def build_complexity_map(
    series: np.ndarray,
    scales=(1, 2, 4, 8, 16),
    window: int = 50,
    m: int = 2,
    r_factor: float = 0.2,
) -> np.ndarray:
    if series.ndim != 2:
        raise ValueError(f"series must be 2D (T, C), got shape {series.shape}")
    T, C = series.shape
    M = np.zeros((C, len(scales), T), dtype=np.float32)
    for c in range(C):
        x = series[:, c].astype(np.float64, copy=False)
        for s_idx, s in enumerate(scales):
            cg = coarse_grain(x, s)
            ent = local_sampen(cg, window=window, m=m, r_factor=r_factor)
            ent_full = np.repeat(ent, s)[:T]
            if len(ent_full) < T:
                pad = np.full(T - len(ent_full), ent_full[-1] if len(ent_full) else 0.0)
                ent_full = np.concatenate([ent_full, pad])
            M[c, s_idx] = ent_full.astype(np.float32)
    return M
