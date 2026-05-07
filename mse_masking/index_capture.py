"""BatchSampler that exposes the indices of the most recent batch."""
from __future__ import annotations

from typing import Iterable, List

from torch.utils.data import BatchSampler


class IndexCapturingBatchSampler(BatchSampler):
    def __init__(self, sampler, batch_size: int, drop_last: bool = False):
        super().__init__(sampler, batch_size, drop_last)
        self.last_indices: List[int] = []

    def __iter__(self) -> Iterable[List[int]]:
        for batch in super().__iter__():
            self.last_indices = list(batch)
            yield batch
