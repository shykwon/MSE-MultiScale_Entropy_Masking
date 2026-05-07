"""Multi-scale entropy guided masker."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np


class MSEMasker:
    def __init__(
        self,
        complexity_map: np.ndarray,
        scales: Sequence[int],
        mask_lengths: Sequence[int],
        mask_ratio: float = 0.4,
        pool_factor: int = 4,
    ):
        if complexity_map.ndim != 3:
            raise ValueError(
                f"complexity_map must be (C,S,T), got {complexity_map.shape}"
            )
        if len(scales) != complexity_map.shape[1]:
            raise ValueError("len(scales) must match complexity_map.shape[1]")
        if len(mask_lengths) != len(scales):
            raise ValueError("len(mask_lengths) must match len(scales)")
        self.M = complexity_map
        self.scales = list(scales)
        self.L = list(mask_lengths)
        self.mask_ratio = float(mask_ratio)
        self.pool_factor = int(pool_factor)

    @classmethod
    def from_cache(
        cls,
        cache_dir: str | Path,
        dataset: str,
        mask_lengths: Sequence[int] | None = None,
        mask_ratio: float = 0.4,
        pool_factor: int = 4,
    ) -> "MSEMasker":
        cache_dir = Path(cache_dir)
        M = np.load(cache_dir / f"{dataset}_complexity.npy")
        meta = json.loads((cache_dir / f"{dataset}_meta.json").read_text())
        scales = meta["scales"]
        if mask_lengths is None:
            mask_lengths = [max(2, 8 * s) for s in scales]
        return cls(
            M,
            scales=scales,
            mask_lengths=mask_lengths,
            mask_ratio=mask_ratio,
            pool_factor=pool_factor,
        )

    def generate_mask(
        self,
        channel_idx: int,
        seq_len: int,
        start_offset: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        mask = np.zeros(seq_len, dtype=bool)
        target_count = int(round(seq_len * self.mask_ratio))
        n_scales = len(self.scales)
        budget_per_scale = max(1, target_count // n_scales)

        for s_idx, L_s in enumerate(self.L):
            comp = self.M[
                channel_idx, s_idx, start_offset : start_offset + seq_len
            ]
            if comp.size != seq_len:
                pad = np.zeros(seq_len - comp.size, dtype=comp.dtype)
                comp = np.concatenate([comp, pad])
            k = max(1, budget_per_scale // max(1, L_s))
            pool_size = max(k, self.pool_factor * k)
            if rng is not None and pool_size < seq_len and self.pool_factor > 1:
                # Stochastic top-k: sample k from the top-pool_size candidates
                # so masks vary across epochs for the same window.
                pool = np.argsort(comp)[-pool_size:]
                top_positions = rng.choice(pool, size=k, replace=False)
            else:
                top_positions = np.argsort(comp)[-k:]
            for pos in top_positions:
                lo = max(0, int(pos) - L_s // 2)
                hi = min(seq_len, int(pos) + L_s // 2)
                mask[lo:hi] = True
        return mask

    def generate_batch_mask(
        self,
        seq_len: int,
        channel_idxs: Sequence[int],
        start_offsets: Sequence[int],
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        B = len(start_offsets)
        C = len(channel_idxs)
        out = np.zeros((B, C, seq_len), dtype=bool)
        for b in range(B):
            for ci, c in enumerate(channel_idxs):
                out[b, ci] = self.generate_mask(
                    channel_idx=c,
                    seq_len=seq_len,
                    start_offset=int(start_offsets[b]),
                    rng=rng,
                )
        return out


def timestep_to_patch_mask(
    ts_mask: np.ndarray, patch_len: int, stride: int
) -> np.ndarray:
    T = ts_mask.shape[-1]
    n_patch = (T - patch_len) // stride + 1
    out = np.zeros(ts_mask.shape[:-1] + (n_patch,), dtype=bool)
    for i in range(n_patch):
        seg = ts_mask[..., i * stride : i * stride + patch_len]
        out[..., i] = seg.mean(axis=-1) > 0.5
    return out
