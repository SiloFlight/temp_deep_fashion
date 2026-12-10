import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from src.config import settings
from src.schema import ImageRecord,LabelSpace
from src.seeding import seed_everything,make_generator,worker_init_fn
from src.data.dataset import DFDataset
from src.data.subsets import stratified_fraction,shuffle_labels
from src.data.transforms import train_transforms,eval_transforms
from src.models.factory import DFResNet,build_model,parameter_groups
from src.training.evaluate import evaluate,to_device
from src.training.loss import compute_loss
from src.training.results import HistoryPoint,RunResult,history_to_state,history_from_state
from src.training.run_config import TrainConfig
from src.training.sampling import IterationBatchSampler
from src.training.schedulers import LearningRateSchedule

@dataclass(frozen=True,kw_only=True)
class TrainingData:
    """The fixed split a run trains and validates on. The test split is deliberately not part of it."""
    train_records : Sequence[ImageRecord]
    val_records : Sequence[ImageRecord]
    space : LabelSpace
    root : Path = settings.DEEP_FASHION_DIR #Folder with img/

def training_records(config : TrainConfig, records : Sequence[ImageRecord]) -> list[ImageRecord]:
    """The training records a config actually uses. Subsets and label shuffles use the split seed,
    so they are the same for every training seed."""
    selected = stratified_fraction(records, config.train_fraction, seed=settings.SPLIT_SEED)
    return shuffle_labels(selected, seed=settings.SPLIT_SEED) if config.shuffle_labels else selected

def validation_subset(records : Sequence[ImageRecord], size : int) -> list[ImageRecord]:
    """A fixed random subset of the validation split, the same for every run."""
    if size >= len(records):
        return list(records)

    kept = sorted(random.Random(settings.SPLIT_SEED).sample(range(len(records)), size))
    return [records[i] for i in kept]

def eval_loader(records : Sequence[ImageRecord], space : LabelSpace, *, root : Path = settings.DEEP_FASHION_DIR, num_workers : int = settings.NUM_WORKERS) -> DataLoader:
    return DataLoader(DFDataset(records, space, eval_transforms(), root=root), batch_size=settings.EVAL_BATCH_SIZE, num_workers=num_workers)

def _save_checkpoint(fp : Path, *, model : DFResNet, optimizer : torch.optim.Optimizer, schedule : LearningRateSchedule,
                     iteration : int, train_seconds : float, losses : list[Tensor], history : list[HistoryPoint]) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_suffix(".tmp")
    torch.save({
        "model" : model.state_dict(),
        "optimizer" : optimizer.state_dict(),
        "schedule" : schedule.state_dict(),
        "iteration" : iteration,
        "train_seconds" : train_seconds,
        "losses" : torch.cat(losses) if losses else torch.zeros(0, 3),
        "history" : history_to_state(history),
    }, tmp)
    #Write then rename, so an interruption never leaves a half-written checkpoint
    tmp.replace(fp)

def train(config : TrainConfig, data : TrainingData, *, device : torch.device, num_workers : int = settings.NUM_WORKERS,
          checkpoint_path : Path | None = None, log : Callable[[str],None] | None = print) -> tuple[RunResult,DFResNet]:
    """Trains for config.epochs over the config's training records. Evaluates on a fixed validation subset at iteration 0
    and evals_per_epoch times per epoch, then on the full validation set at the end. Resumes from checkpoint_path if it exists."""
    seed_everything(config.seed)

    space = data.space
    records = training_records(config, data.train_records)

    total_iterations = config.total_iterations(len(records))
    eval_every = config.eval_every(len(records))

    if total_iterations < 1:
        raise ValueError(f"No training iterations: {len(records)} training records, {config.epochs:g} epochs")

    #Built right after seeding, so head (and scratch backbone) initialization depends only on the seed
    model = build_model(config.arch, space, pretrained=config.pretrained).to(device)
    optimizer = torch.optim.AdamW(parameter_groups(model, backbone_lr=config.backbone_lr, head_lr=config.head_lr), weight_decay=config.weight_decay)
    schedule = LearningRateSchedule(config.scheduler, optimizer)

    iteration,train_seconds = 0,0.0
    losses : list[Tensor] = []
    history : list[HistoryPoint] = []

    if checkpoint_path is not None and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        iteration,train_seconds = state["iteration"],state["train_seconds"]
        losses = [state["losses"]]
        history = history_from_state(state["history"])

        if log:
            log(f"Resumed from iteration {iteration} ({checkpoint_path})")

    if log and iteration == 0:
        log(f"Run {config.run_id}: {len(records):,} training images, {total_iterations:,} iterations "
            f"({config.epochs:g} epochs of {config.iterations_per_epoch(len(records)):,}), evaluating every {eval_every:,}")

    val_subset_loader = eval_loader(validation_subset(data.val_records, config.eval_subset_size), space, root=data.root, num_workers=num_workers)

    def evaluate_subset() -> None:
        report = evaluate(model, val_subset_loader, space, device, iteration=iteration, samples_seen=iteration * config.batch_size, train_seconds=train_seconds)
        schedule.step_evaluation(report.metrics.score)
        history.append(HistoryPoint(report=report, learning_rates=tuple(schedule.learning_rates())))

        if log:
            recent = torch.cat(losses)[-eval_every:].mean(dim=0)[0].item() if iteration > 0 else float("nan")
            log(f"iter {iteration:>6}/{total_iterations} (epoch {iteration / config.iterations_per_epoch(len(records)):.2f}) | train loss {recent:.4f} | "
                f"val loss {report.loss.total:.4f} (cat {report.loss.category:.4f}, attr {report.loss.attribute:.4f}) | "
                f"cat acc {report.metrics.category_accuracy:.4f} cat F1 {report.metrics.category_macro_f1:.4f} "
                f"attr F1 {report.metrics.attribute_macro_f1:.4f} | {train_seconds / 60:.1f} min")

        if checkpoint_path is not None:
            _save_checkpoint(checkpoint_path, model=model, optimizer=optimizer, schedule=schedule, iteration=iteration,
                             train_seconds=train_seconds, losses=losses, history=history)

    if not history:
        evaluate_subset()

    train_loader = DataLoader(
        DFDataset(records, space, train_transforms(), root=data.root),
        batch_sampler=IterationBatchSampler(len(records), config.batch_size, total_iterations, seed=config.seed, start_iteration=iteration),
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        generator=make_generator(config.seed * 1_000_003 + iteration), #Augmentation randomness, distinct after a resume
        pin_memory=device.type == "cuda",
    )

    pending : list[Tensor] = []
    model.train()
    started = time.perf_counter()

    for batch in train_loader:
        batch = to_device(batch, device)

        loss = compute_loss(model(batch.image), batch)

        optimizer.zero_grad(set_to_none=True)
        loss.total.backward()
        optimizer.step()

        schedule.step_iteration()
        #Kept on the device and copied in bulk at each evaluation, to avoid a device sync every iteration
        pending.append(torch.stack([l.detach().float() for l in loss]))
        iteration += 1

        if iteration % eval_every == 0 or iteration == total_iterations:
            losses.append(torch.stack(pending).cpu())
            pending = []
            train_seconds += time.perf_counter() - started

            evaluate_subset()

            model.train()
            started = time.perf_counter()

    final = evaluate(model, eval_loader(data.val_records, space, root=data.root, num_workers=num_workers), space, device,
                     iteration=iteration, samples_seen=iteration * config.batch_size, train_seconds=train_seconds, keep_predictions=True)

    if log:
        log(f"Full validation ({final.eval_size:,} images): cat acc {final.metrics.category_accuracy:.4f} "
            f"cat F1 {final.metrics.category_macro_f1:.4f} attr F1 {final.metrics.attribute_macro_f1:.4f} score {final.metrics.score:.4f}")

    result = RunResult(
        config=config,
        train_size=len(records),
        iterations_per_epoch=config.iterations_per_epoch(len(records)),
        eval_every=eval_every,
        iteration_losses=torch.cat(losses),
        history=tuple(history),
        final=final,
    )

    return result,model
