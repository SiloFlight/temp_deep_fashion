from dataclasses import dataclass

import torch
from torch import Tensor

from src.metrics import ClassificationMetrics
from src.training.evaluate import EvalReport
from src.training.loss import LossValues
from src.training.run_config import TrainConfig

@dataclass(frozen=True,kw_only=True)
class HistoryPoint:
    report : EvalReport #On the fixed validation subset
    learning_rates : tuple[float,...] #Per parameter group (backbone, heads) at the time of the evaluation

@dataclass(frozen=True,kw_only=True)
class RunResult:
    config : TrainConfig
    train_size : int #Training records actually used (after train_fraction)
    iterations_per_epoch : int
    eval_every : int #Iterations between validation-subset evaluations
    iteration_losses : Tensor # [iterations, 3]: total, category, attribute loss of every training batch
    history : tuple[HistoryPoint,...] #Validation-subset evaluations, starting at iteration 0
    final : EvalReport #Full validation set after the last iteration, with predictions

    @property
    def iterations(self) -> int:
        return len(self.iteration_losses)

    def epoch_at(self, iteration : int) -> float:
        return iteration / self.iterations_per_epoch

    @property
    def final_train_loss(self) -> LossValues:
        """Mean training loss over the last evaluation interval."""
        return LossValues(*self.iteration_losses[-self.eval_every:].mean(dim=0).tolist())

def report_to_state(report : EvalReport) -> dict:
    """Tensors and primitives only, for checkpoints (torch.save with weights_only loading). Predictions are not included."""
    return {
        "iteration" : report.iteration,
        "samples_seen" : report.samples_seen,
        "train_seconds" : report.train_seconds,
        "loss" : list(report.loss),
        "eval_size" : report.metrics.eval_size,
        "category_confusion" : report.metrics.category_confusion,
        "attribute_counts" : report.metrics.attribute_counts,
    }

def report_from_state(state : dict) -> EvalReport:
    return EvalReport(
        iteration=state["iteration"],
        samples_seen=state["samples_seen"],
        train_seconds=state["train_seconds"],
        loss=LossValues(*state["loss"]),
        metrics=ClassificationMetrics(eval_size=state["eval_size"],
                                      category_confusion=torch.as_tensor(state["category_confusion"]),
                                      attribute_counts=torch.as_tensor(state["attribute_counts"])),
    )

def history_to_state(history : list[HistoryPoint]) -> list[dict]:
    return [{"report" : report_to_state(p.report), "learning_rates" : list(p.learning_rates)} for p in history]

def history_from_state(state : list[dict]) -> list[HistoryPoint]:
    return [HistoryPoint(report=report_from_state(p["report"]), learning_rates=tuple(p["learning_rates"])) for p in state]
