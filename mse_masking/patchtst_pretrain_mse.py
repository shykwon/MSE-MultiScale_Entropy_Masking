"""PatchTST self-supervised pretraining with MSE-guided masking."""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_SEED = os.environ.get('PATCHTST_SEED')
if _SEED is not None:
    _SEED = int(_SEED)
    random.seed(_SEED)
    np.random.seed(_SEED)
    torch.manual_seed(_SEED)
    torch.cuda.manual_seed_all(_SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SSL_DIR = PROJECT_ROOT / "PatchTST" / "PatchTST_self_supervised"
sys.path.insert(0, str(SSL_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "mse_masking"))

from src.basics import set_device  # noqa: E402
from src.callback.tracking import SaveModelCB  # noqa: E402
from src.callback.transforms import RevInCB  # noqa: E402
from src.learner import Learner  # noqa: E402
from src.models.patchTST import PatchTST  # noqa: E402

from datautils_mse import get_dls_mse  # noqa: E402
from mse_callbacks import MSEPatchMaskCB  # noqa: E402
from mse_masker import MSEMasker  # noqa: E402


# ETT train split has border1 == 0, so dataloader idx == absolute series offset.
ETT_TRAIN_OFFSET = 0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dset_pretrain", type=str, default="etth1")
    p.add_argument("--mse_dataset", type=str, default=None)
    p.add_argument("--complexity_cache_dir", type=Path,
                   default=PROJECT_ROOT / "cache" / "complexity")
    p.add_argument("--mse_mask_lengths", type=int, nargs="+",
                   default=[8, 16, 32, 64, 128])
    p.add_argument("--mse_pool_factor", type=int, default=4)
    p.add_argument("--context_points", type=int, default=512)
    p.add_argument("--target_points", type=int, default=96)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--scaler", type=str, default="standard")
    p.add_argument("--features", type=str, default="M")
    p.add_argument("--patch_len", type=int, default=12)
    p.add_argument("--stride", type=int, default=12)
    p.add_argument("--revin", type=int, default=1)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--n_heads", type=int, default=16)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--head_dropout", type=float, default=0.2)
    p.add_argument("--mask_ratio", type=float, default=0.4)
    p.add_argument("--n_epochs_pretrain", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--pretrained_model_id", type=int, default=1)
    p.add_argument("--model_type", type=str, default="based_model")
    return p.parse_args()


def get_model(c_in, args):
    num_patch = (max(args.context_points, args.patch_len) - args.patch_len) // args.stride + 1
    print("number of patches:", num_patch)
    model = PatchTST(
        c_in=c_in,
        target_dim=args.target_points,
        patch_len=args.patch_len,
        stride=args.stride,
        num_patch=num_patch,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_model=args.d_model,
        shared_embedding=True,
        d_ff=args.d_ff,
        dropout=args.dropout,
        head_dropout=args.head_dropout,
        act="relu",
        head_type="pretrain",
        res_attention=False,
    )
    print("number of model params", sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model


DSET_TO_CACHE = {
    "etth1": "ETTh1",
    "etth2": "ETTh2",
    "ettm1": "ETTm1",
    "ettm2": "ETTm2",
}


def build_callbacks(args, dls, masker):
    cbs = [RevInCB(dls.vars, denorm=False)] if args.revin else []
    cbs += [
        MSEPatchMaskCB(
            masker=masker,
            patch_len=args.patch_len,
            stride=args.stride,
            mask_ratio=args.mask_ratio,
            train_offset=ETT_TRAIN_OFFSET,
            train_loader=dls.train,
            debug=False,
        ),
        SaveModelCB(monitor="valid_loss", fname=args.save_pretrained_model, path=args.save_path),
    ]
    return cbs


def main():
    args = parse_args()
    if args.mse_dataset is None:
        args.mse_dataset = DSET_TO_CACHE[args.dset_pretrain]
    args.dset = args.dset_pretrain

    pool_tag = "" if args.mse_pool_factor == 4 else f"_p{args.mse_pool_factor}"
    save_name = (
        f"patchtst_pretrained_msemask{pool_tag}_cw{args.context_points}"
        f"_patch{args.patch_len}_stride{args.stride}"
        f"_epochs-pretrain{args.n_epochs_pretrain}"
        f"_mask{args.mask_ratio}_model{args.pretrained_model_id}"
    )
    save_dir = SSL_DIR / "saved_models" / args.dset_pretrain / "masked_patchtst" / args.model_type
    save_dir.mkdir(parents=True, exist_ok=True)
    args.save_pretrained_model = save_name
    args.save_path = str(save_dir) + "/"
    print("args:", args)

    set_device()

    dls = get_dls_mse(args)
    model = get_model(dls.vars, args)

    masker = MSEMasker.from_cache(
        cache_dir=args.complexity_cache_dir,
        dataset=args.mse_dataset,
        mask_lengths=args.mse_mask_lengths,
        mask_ratio=args.mask_ratio,
        pool_factor=args.mse_pool_factor,
    )
    print(
        f"[masker] dataset={args.mse_dataset} map={masker.M.shape} "
        f"scales={masker.scales} mask_lengths={masker.L} ratio={masker.mask_ratio}"
    )

    loss_func = torch.nn.MSELoss(reduction="mean")
    learn = Learner(dls, model, loss_func, lr=args.lr, cbs=build_callbacks(args, dls, masker))
    suggested_lr = learn.lr_finder()
    print("suggested_lr", suggested_lr)

    # lr_finder mutates learner state; rebuild for the actual training run.
    dls = get_dls_mse(args)
    model = get_model(dls.vars, args)
    learn = Learner(dls, model, loss_func, lr=suggested_lr, cbs=build_callbacks(args, dls, masker))
    learn.fit_one_cycle(n_epochs=args.n_epochs_pretrain, lr_max=suggested_lr)

    pd.DataFrame(
        {
            "train_loss": learn.recorder["train_loss"],
            "valid_loss": learn.recorder["valid_loss"],
        }
    ).to_csv(args.save_path + args.save_pretrained_model + "_losses.csv", float_format="%.6f", index=False)
    print("pretraining (MSE-guided) completed")


if __name__ == "__main__":
    main()
