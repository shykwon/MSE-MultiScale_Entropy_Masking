"""Integration sanity check: dataloaders + MSEPatchMaskCB + one PatchTST forward."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SSL_DIR = PROJECT_ROOT / "PatchTST" / "PatchTST_self_supervised"
sys.path.insert(0, str(SSL_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "mse_masking"))

from src.callback.patch_mask import create_patch, random_masking  # noqa: E402
from src.models.patchTST import PatchTST  # noqa: E402

from datautils_mse import get_dls_mse  # noqa: E402
from mse_callbacks import MSEPatchMaskCB  # noqa: E402
from mse_masker import MSEMasker  # noqa: E402


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    params = SimpleNamespace(
        dset="etth1",
        context_points=512,
        target_points=96,
        features="M",
        batch_size=8,
        num_workers=0,
    )
    dls = get_dls_mse(params)
    print(f"[dls] train={len(dls.train)} val={len(dls.valid)} test={len(dls.test)}")

    masker = MSEMasker.from_cache(
        cache_dir=PROJECT_ROOT / "cache" / "complexity",
        dataset="ETTh1",
        mask_lengths=[8, 16, 32, 64, 128],
        mask_ratio=0.4,
    )
    print(f"[masker] map shape={masker.M.shape} scales={masker.scales} L={masker.L}")

    train_iter = iter(dls.train)
    xb, yb = next(train_iter)
    indices = list(dls.train.batch_sampler.last_indices)
    print(f"[batch] xb={tuple(xb.shape)} yb={tuple(yb.shape)} idx[:8]={indices[:8]}")

    bs, seq_len, n_vars = xb.shape
    patch_len, stride = 12, 12
    num_patch = (max(seq_len, patch_len) - patch_len) // stride + 1
    model = PatchTST(
        c_in=n_vars,
        target_dim=96,
        patch_len=patch_len,
        stride=stride,
        num_patch=num_patch,
        n_layers=2,
        n_heads=4,
        d_model=64,
        shared_embedding=True,
        d_ff=128,
        dropout=0.0,
        head_dropout=0.0,
        act="relu",
        head_type="pretrain",
        res_attention=False,
    ).to(device)

    class StubLearner:
        def __init__(self, xb, dl):
            self.xb = xb
            self.yb = None
            self.dl = dl

    learner = StubLearner(xb.to(device), dls.train)

    cb = MSEPatchMaskCB(
        masker=masker,
        patch_len=patch_len,
        stride=stride,
        mask_ratio=0.4,
        train_offset=0,
        train_loader=dls.train,
        debug=True,
    )
    cb.learner = learner
    cb.xb = learner.xb
    cb.before_forward()
    print(f"[mse stats] {cb.last_stats}")

    out = model(learner.xb)
    print(f"[forward] model output shape={tuple(out.shape)}")
    print(f"[mse mask ratio] target={cb.mask_ratio} actual_patch={cb.mask.float().mean().item():.3f}")

    xb_patch, _ = create_patch(xb.to(device), patch_len, stride)
    _, _, rmask, _ = random_masking(xb_patch, 0.4)
    print(f"[random mask ratio] {rmask.float().mean().item():.3f}")

    out_dir = PROJECT_ROOT / "results" / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = 0
    chan = 0
    abs_start = int(indices[sample_idx])
    series = xb[sample_idx, :, chan].cpu().numpy()
    comp = masker.M[chan, :, abs_start : abs_start + seq_len]

    ts_mask = masker.generate_mask(channel_idx=chan, seq_len=seq_len, start_offset=abs_start)
    rand_ts_mask = (np.random.rand(seq_len) < 0.4)

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(series, color="black", lw=0.7)
    axes[0].fill_between(
        np.arange(seq_len), series.min(), series.max(),
        where=ts_mask, alpha=0.25, color="C1", label="MSE mask",
    )
    axes[0].set_title(f"ETTh1 ch=0 sample {sample_idx} (MSE-guided mask, abs={abs_start})")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(series, color="black", lw=0.7)
    axes[1].fill_between(
        np.arange(seq_len), series.min(), series.max(),
        where=rand_ts_mask, alpha=0.25, color="C2", label="random mask",
    )
    axes[1].set_title("Same window with i.i.d. random mask (ratio=0.4)")
    axes[1].legend(loc="upper right", fontsize=8)

    for s_idx, s in enumerate(masker.scales):
        axes[2].plot(comp[s_idx], lw=0.8, label=f"scale={s}")
    axes[2].set_title("Local SampEn (per scale) over the sample window")
    axes[2].legend(loc="upper right", fontsize=8, ncol=len(masker.scales))

    im = axes[3].imshow(
        comp,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        extent=(0, seq_len, -0.5, len(masker.scales) - 0.5),
    )
    axes[3].set_yticks(range(len(masker.scales)))
    axes[3].set_yticklabels([str(s) for s in masker.scales])
    axes[3].set_xlabel("time within window")
    axes[3].set_ylabel("scale")
    fig.colorbar(im, ax=axes[3], orientation="vertical", fraction=0.04)

    fig.tight_layout()
    out_png = out_dir / "mask_compare_etth1.png"
    fig.savefig(out_png, dpi=120)
    print(f"[viz] saved {out_png}")

    actual_ratio = cb.mask.float().mean().item()
    ok_ratio = abs(actual_ratio - 0.4) <= 0.05
    ok_forward = out.shape == xb_patch.shape
    print(
        f"[check] mask_ratio_close=0.4±0.05 -> {ok_ratio} | "
        f"forward shape match -> {ok_forward}"
    )
    if not (ok_ratio and ok_forward):
        sys.exit(1)
    print("[ok] sanity passed")


if __name__ == "__main__":
    main()
