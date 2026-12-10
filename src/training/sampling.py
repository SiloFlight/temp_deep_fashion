import math
from typing import Iterator

import torch
from torch.utils.data import Sampler

class IterationBatchSampler(Sampler[list[int]]):
    """Yields exactly `iterations` batches of indices, reshuffling at each epoch boundary.
    Epoch e uses a permutation seeded by (seed, e), so the batch at any iteration depends only on the seed:
    a resumed run sees the same batches as an uninterrupted one. The last batch of each epoch is partial, so every sample is used once per epoch."""

    def __init__(self, num_samples : int, batch_size : int, iterations : int, *, seed : int, start_iteration : int = 0):
        if num_samples < 1:
            raise ValueError("No samples to draw batches from")

        self.num_samples = num_samples
        self.batch_size = batch_size
        self.iterations = iterations
        self.seed = seed
        self.start_iteration = start_iteration
        self.batches_per_epoch = math.ceil(num_samples / batch_size)

    def _permutation(self, epoch : int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.seed * 100_003 + epoch)
        return torch.randperm(self.num_samples, generator=generator)

    def __iter__(self) -> Iterator[list[int]]:
        epoch,offset = divmod(self.start_iteration, self.batches_per_epoch)
        permutation = self._permutation(epoch)

        for _ in range(self.start_iteration, self.iterations):
            if offset == self.batches_per_epoch:
                epoch,offset = epoch + 1,0
                permutation = self._permutation(epoch)

            yield permutation[offset * self.batch_size:(offset + 1) * self.batch_size].tolist()
            offset += 1

    def __len__(self) -> int:
        return self.iterations - self.start_iteration
