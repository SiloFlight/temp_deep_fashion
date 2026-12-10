"""Saved training runs. Each run lives under results/runs/<run_id>/ (committed) with its weights in
results/weights/<run_id>/ (not committed). A run with saved results is never retrained."""
from pathlib import Path
from typing import Callable, Literal, Mapping

import pandas as pd
import torch

from src.config import settings
from src.schema import LabelSpace
from src.models.factory import DFResNet,build_model
from src.training.loop import TrainingData,train
from src.training.results import RunResult
from src.training.run_config import TrainConfig
from src.experiments.storage import save_run,load_run

RunStatus = Literal['done','checkpoint','missing']

def runs_dir(results_dir : Path | None = None) -> Path:
    return (settings.RESULTS_DIR if results_dir is None else results_dir) / "runs"

def run_dir(config : TrainConfig, results_dir : Path | None = None) -> Path:
    return runs_dir(results_dir) / config.run_id

def weights_dir(config : TrainConfig, results_dir : Path | None = None) -> Path:
    return (settings.RESULTS_DIR if results_dir is None else results_dir) / "weights" / config.run_id

def run_status(config : TrainConfig, results_dir : Path | None = None) -> RunStatus:
    if (run_dir(config, results_dir) / "summary.json").exists():
        return 'done'
    if (weights_dir(config, results_dir) / "checkpoint.pt").exists():
        return 'checkpoint'
    return 'missing'

def load_result(config : TrainConfig, results_dir : Path | None = None) -> RunResult | None:
    return load_run(run_dir(config, results_dir)) if run_status(config, results_dir) == 'done' else None

def require_result(config : TrainConfig, experiment : str, results_dir : Path | None = None) -> RunResult:
    """For the notebook, which never trains: the saved result, or an error naming the command that produces it."""
    result = load_result(config, results_dir)

    if result is None:
        raise FileNotFoundError(f"No saved result for run {config.run_id} in {runs_dir(results_dir)}. "
                                f"Train it with `deepfashion train {experiment}` (profile {settings.PROFILE}), "
                                f"or point DEEPFASHION_RESULTS_DIR at a results folder that has it.")

    return result

def run_or_load(config : TrainConfig, data : TrainingData, *, device : torch.device, num_workers : int = settings.NUM_WORKERS,
                results_dir : Path | None = None, log : Callable[[str],None] | None = print) -> RunResult:
    """Loads the saved result for this config, or trains it (resuming from a checkpoint if one exists) and saves it."""
    cached = load_result(config, results_dir)

    if cached is not None:
        if log:
            log(f"Loaded saved run {config.run_id}")
        return cached

    weights = weights_dir(config, results_dir)
    weights.mkdir(parents=True, exist_ok=True)
    checkpoint = weights / "checkpoint.pt"

    result,model = train(config, data, device=device, num_workers=num_workers, checkpoint_path=checkpoint, log=log)

    torch.save(model.state_dict(), weights / "final_model.pt")
    save_run(result, run_dir(config, results_dir), data.space)
    checkpoint.unlink(missing_ok=True)

    return result

def load_model(config : TrainConfig, space : LabelSpace, device : torch.device, results_dir : Path | None = None) -> DFResNet:
    """The trained weights of a finished run, in eval mode. Needs results/weights, which is not committed."""
    fp = weights_dir(config, results_dir) / "final_model.pt"

    if not fp.exists():
        raise FileNotFoundError(f"No weights for run {config.run_id} at {fp}: weights stay on the machine that trained the run")

    model = build_model(config.arch, space, pretrained=False)
    model.load_state_dict(torch.load(fp, map_location="cpu", weights_only=True))
    return model.to(device).eval()

def run_table(results : Mapping[str,RunResult]) -> pd.DataFrame:
    """The E8 run log: every run's hyperparameters and its training and full-validation results."""
    rows = {}

    for name,result in results.items():
        config,final = result.config,result.final.metrics
        scheduler = config.scheduler

        rows[name] = {
            "run id" : config.run_id,
            "arch" : config.arch,
            "pretrained" : config.pretrained,
            "lr (backbone / heads)" : f"{config.backbone_lr:g} / {config.head_lr:g}",
            "schedule" : scheduler.kind,
            "batch" : config.batch_size,
            "epochs" : config.epochs,
            "iterations" : result.iterations,
            "train fraction" : config.train_fraction,
            "shuffled labels" : config.shuffle_labels,
            "seed" : config.seed,
            "train loss" : result.final_train_loss.total,
            "val loss" : result.final.loss.total,
            "val cat acc" : final.category_accuracy,
            "val cat F1" : final.category_macro_f1,
            "val attr F1" : final.attribute_macro_f1,
            "val score" : final.score,
            "train minutes" : result.final.train_seconds / 60,
        }

    return pd.DataFrame.from_dict(rows, orient="index")
