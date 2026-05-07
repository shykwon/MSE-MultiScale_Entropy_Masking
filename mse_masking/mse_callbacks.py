"""MSE-guided patch masking callback for PatchTST self-supervised pretraining."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

SSL_DIR = Path(__file__).resolve().parent.parent / "PatchTST" / "PatchTST_self_supervised"
if str(SSL_DIR) not in sys.path:
    sys.path.insert(0, str(SSL_DIR))

from src.callback.core import Callback  # noqa: E402
from src.callback.patch_mask import create_patch, random_masking  # noqa: E402

from mse_masker import MSEMasker  # noqa: E402


class MSEPatchMaskCB(Callback):
    def __init__(
        self,
        masker: MSEMasker,
        patch_len: int,
        stride: int,
        mask_ratio: float,
        train_offset: int,
        train_loader,
        debug: bool = False,
    ):
        self.masker = masker
        self.patch_len = patch_len
        self.stride = stride
        self.mask_ratio = mask_ratio
        self.train_offset = train_offset
        self.train_loader = train_loader
        self.debug = debug
        self.last_stats: Optional[dict] = None
        self._np_rng = np.random.default_rng(0)

    def before_fit(self):
        self.learner.loss_func = self._loss

    def before_forward(self):
        if self._is_train_phase():
            self._mse_patch_mask()
        else:
            # Validation/test: fall back to random masking so valid_loss stays
            # comparable to the random-masking baseline.
            self._random_patch_mask()

    def _is_train_phase(self) -> bool:
        try:
            sampler = self.train_loader.batch_sampler
            return getattr(sampler, "last_indices", None) is not None and len(
                sampler.last_indices
            ) > 0 and getattr(self.learner, "dl", None) is self.train_loader
        except AttributeError:
            return False

    def _random_patch_mask(self):
        xb_patch, _ = create_patch(self.xb, self.patch_len, self.stride)
        xb_mask, _, mask, _ = random_masking(xb_patch, self.mask_ratio)
        self.mask = mask.bool()
        self.learner.xb = xb_mask
        self.learner.yb = xb_patch

    def _mse_patch_mask(self):
        sampler = self.train_loader.batch_sampler
        indices: List[int] = list(sampler.last_indices)

        xb = self.xb
        bs, seq_len, n_vars = xb.shape
        device = xb.device

        if len(indices) != bs:
            self._random_patch_mask()
            return

        ts_mask = np.zeros((bs, n_vars, seq_len), dtype=bool)
        for b, idx in enumerate(indices):
            start = self.train_offset + int(idx)
            for c in range(n_vars):
                ts_mask[b, c] = self.masker.generate_mask(
                    channel_idx=c,
                    seq_len=seq_len,
                    start_offset=start,
                    rng=self._np_rng,
                )

        xb_patch, num_patch = create_patch(xb, self.patch_len, self.stride)
        # create_patch trims the leading edge; align ts_mask to the kept tail.
        tgt_len = self.patch_len + self.stride * (num_patch - 1)
        s_begin = seq_len - tgt_len
        ts_mask_aligned = ts_mask[:, :, s_begin:]

        patch_mask_np = np.zeros((bs, num_patch, n_vars), dtype=np.float32)
        for p in range(num_patch):
            seg = ts_mask_aligned[:, :, p * self.stride : p * self.stride + self.patch_len]
            patch_mask_np[:, p, :] = (seg.mean(axis=-1) > 0.5).astype(np.float32)

        mask_t = torch.from_numpy(patch_mask_np).to(device)
        xb_masked = xb_patch * (1.0 - mask_t).unsqueeze(-1)

        if self.debug:
            self.last_stats = {
                "ts_mask_ratio": float(ts_mask.mean()),
                "patch_mask_ratio": float(mask_t.mean().item()),
                "num_patch": int(num_patch),
                "indices": indices[:8],
            }

        self.mask = mask_t.bool()
        self.learner.xb = xb_masked
        self.learner.yb = xb_patch

    def _loss(self, preds, target):
        loss = (preds - target) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * self.mask).sum() / self.mask.sum().clamp(min=1.0)
        return loss
