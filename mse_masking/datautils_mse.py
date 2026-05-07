"""DataLoader builder that injects an IndexCapturingBatchSampler on the train split."""
from __future__ import annotations

import sys
from pathlib import Path

from torch.utils.data import DataLoader, RandomSampler

SSL_DIR = Path(__file__).resolve().parent.parent / "PatchTST" / "PatchTST_self_supervised"
if str(SSL_DIR) not in sys.path:
    sys.path.insert(0, str(SSL_DIR))

from datautils import get_dls  # noqa: E402

from index_capture import IndexCapturingBatchSampler  # noqa: E402


def get_dls_mse(params):
    dls = get_dls(params)

    train_dataset = dls.train.dataset
    base_sampler = RandomSampler(train_dataset)
    capturing = IndexCapturingBatchSampler(
        base_sampler,
        batch_size=params.batch_size,
        drop_last=False,
    )
    dls.train = DataLoader(
        train_dataset,
        batch_sampler=capturing,
        num_workers=params.num_workers,
    )
    return dls
