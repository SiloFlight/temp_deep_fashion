"""Pipeline sanity checks from the M2 guide that are not ordinary training runs: E3 (overfit one batch) and throughput."""
import time
from dataclasses import dataclass
from typing import Sequence

import torch

from src.config import settings
from src.schema import ImageExample,ImageRecord,LabelSpace
from src.seeding import worker_init_fn,make_generator
from src.data.dataset import DFDataset
from src.data.transforms import train_transforms
from src.models.factory import Architecture,DFResNet,build_model,parameter_groups
from src.training.evaluate import to_device
from src.training.loss import LossValues,compute_loss
from src.training.sampling import IterationBatchSampler

@dataclass(frozen=True,kw_only=True)
class OverfitLogEntry:
    step : int
    loss : LossValues
    category_accuracy : float

def overfit_batch(model : DFResNet, batch : ImageExample, device : torch.device, *, steps : int = settings.OVERFIT_STEPS, lr : float = settings.OVERFIT_LR, log_every : int = settings.OVERFIT_LOG_EVERY) -> list[OverfitLogEntry]:
    """E3: trains on one fixed batch with Adam and no weight decay. Loss and accuracy are measured on the batch in training mode."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batch = to_device(batch, device)

    log = []

    for step in range(1, steps + 1):
        output = model(batch.image)
        loss = compute_loss(output, batch)

        optimizer.zero_grad(set_to_none=True)
        loss.total.backward()
        optimizer.step()

        if step == 1 or step % log_every == 0:
            accuracy = (output.category_logits.argmax(dim=1) == batch.category).float().mean().item()
            log.append(OverfitLogEntry(step=step, loss=LossValues(*(l.item() for l in loss)), category_accuracy=accuracy))

    return log

def _synchronize() -> None:
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()

def seconds_per_iteration(arch : Architecture, records : Sequence[ImageRecord], space : LabelSpace, device : torch.device, *,
                          batch_size : int = settings.BATCH_SIZE, num_workers : int = settings.NUM_WORKERS,
                          iterations : int = settings.THROUGHPUT_ITERATIONS, warmup : int = settings.THROUGHPUT_WARMUP, lr : float = settings.BACKBONE_LR) -> float:
    """Wall time of a full training iteration (data loading, forward, backward, step) with the real loader.
    Uses random weights: compute does not depend on the weights, and nothing is downloaded."""
    model = build_model(arch, space, pretrained=False).to(device)
    optimizer = torch.optim.AdamW(parameter_groups(model, backbone_lr=lr, head_lr=lr))
    model.train()

    loader = torch.utils.data.DataLoader(
        DFDataset(records, space, train_transforms()),
        batch_sampler=IterationBatchSampler(len(records), batch_size, warmup + iterations, seed=0),
        num_workers=num_workers, worker_init_fn=worker_init_fn, generator=make_generator(0),
    )

    started = 0.0

    for i,batch in enumerate(loader):
        if i == warmup:
            _synchronize()
            started = time.perf_counter()

        batch = to_device(batch, device)
        loss = compute_loss(model(batch.image), batch)
        optimizer.zero_grad(set_to_none=True)
        loss.total.backward()
        optimizer.step()

    #Wait for queued device work before stopping the clock
    _synchronize()

    return (time.perf_counter() - started) / iterations
