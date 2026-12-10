"""Reading and writing results as committable files: JSON for anything a person reads, compressed .npz for arrays.
Model weights are never written here (see runs.weights_dir)."""
import json
from pathlib import Path

import numpy as np
import torch

from src.metrics import ClassificationMetrics,Predictions
from src.schema import LabelSpace
from src.training.evaluate import EvalReport
from src.training.loss import LossValues
from src.training.results import HistoryPoint,RunResult
from src.training.run_config import TrainConfig

def metric_summary(metrics : ClassificationMetrics) -> dict:
    return {
        "eval_size" : metrics.eval_size,
        "category_accuracy" : metrics.category_accuracy,
        "category_macro_f1" : metrics.category_macro_f1,
        "attribute_macro_f1" : metrics.attribute_macro_f1,
        "score" : metrics.score,
        "attributes_scored" : metrics.attribute.num_scored,
    }

def per_class_summary(metrics : ClassificationMetrics, space : LabelSpace) -> dict:
    """Per-class F1 by name: every category, and every attribute with at least one true example (the others cannot be scored)."""
    category,attribute = metrics.category,metrics.attribute

    return {
        "category_f1" : {cat.name : f1 for cat,f1 in zip(space.categories, category.f1.tolist())},
        "attribute_f1" : {attr.name : f1 for attr,f1,support in zip(space.attributes, attribute.f1.tolist(), attribute.support.tolist()) if support > 0},
    }

def _report_summary(report : EvalReport) -> dict:
    return {
        "iteration" : report.iteration,
        "samples_seen" : report.samples_seen,
        "train_seconds" : report.train_seconds,
        "loss" : report.loss._asdict(),
        **metric_summary(report.metrics),
    }

def save_predictions(predictions : Predictions, fp : Path) -> None:
    """Boolean attribute matrices are bit-packed; the file is compressed. A 42k-image validation set takes a few hundred KB."""
    arrays = {
        "category_targets" : predictions.category_targets.numpy().astype(np.int16),
        "category_predictions" : predictions.category_predictions.numpy().astype(np.int16),
        "attribute_targets" : np.packbits(predictions.attribute_targets.numpy(), axis=1),
        "attribute_predictions" : np.packbits(predictions.attribute_predictions.numpy(), axis=1),
        "num_attributes" : np.array(predictions.attribute_targets.shape[1]),
    }

    if predictions.category_probabilities is not None:
        arrays["category_probabilities"] = predictions.category_probabilities.numpy().astype(np.float16)

    np.savez_compressed(fp, **arrays)

def load_predictions(fp : Path) -> Predictions:
    with np.load(fp) as arrays:
        num_attributes = int(arrays["num_attributes"])
        unpack = lambda name: torch.from_numpy(np.unpackbits(arrays[name], axis=1, count=num_attributes).astype(bool))

        return Predictions(
            category_targets=torch.from_numpy(arrays["category_targets"].astype(np.int64)),
            category_predictions=torch.from_numpy(arrays["category_predictions"].astype(np.int64)),
            attribute_targets=unpack("attribute_targets"),
            attribute_predictions=unpack("attribute_predictions"),
            category_probabilities=torch.from_numpy(arrays["category_probabilities"]) if "category_probabilities" in arrays else None,
        )

def save_run(result : RunResult, directory : Path, space : LabelSpace) -> None:
    """config.json, summary.json (readable), metrics.npz (confusions, attribute counts, losses), predictions.npz (final validation)."""
    directory.mkdir(parents=True, exist_ok=True)

    (directory / "config.json").write_text(json.dumps(result.config.to_dict(), indent=2))

    (directory / "summary.json").write_text(json.dumps({
        "run_id" : result.config.run_id,
        "train_size" : result.train_size,
        "iterations" : result.iterations,
        "iterations_per_epoch" : result.iterations_per_epoch,
        "eval_every" : result.eval_every,
        "train_minutes" : result.final.train_seconds / 60,
        "final_train_loss" : result.final_train_loss._asdict(),
        "final_validation" : {"loss" : result.final.loss._asdict(), **metric_summary(result.final.metrics), **per_class_summary(result.final.metrics, space)},
        "history" : [{**_report_summary(p.report), "epoch" : result.epoch_at(p.report.iteration), "learning_rates" : list(p.learning_rates)}
                     for p in result.history],
    }, indent=2))

    np.savez_compressed(
        directory / "metrics.npz",
        iteration_losses=result.iteration_losses.numpy(),
        history_confusions=np.stack([p.report.metrics.category_confusion.numpy() for p in result.history]),
        history_attribute_counts=np.stack([p.report.metrics.attribute_counts.numpy() for p in result.history]),
        final_confusion=result.final.metrics.category_confusion.numpy(),
        final_attribute_counts=result.final.metrics.attribute_counts.numpy(),
    )

    if result.final.predictions is not None:
        save_predictions(result.final.predictions, directory / "predictions.npz")

def _report(summary : dict, confusion : np.ndarray, attribute_counts : np.ndarray, predictions : Predictions | None = None) -> EvalReport:
    return EvalReport(
        iteration=summary["iteration"],
        samples_seen=summary["samples_seen"],
        train_seconds=summary["train_seconds"],
        loss=LossValues(**summary["loss"]),
        metrics=ClassificationMetrics(eval_size=summary["eval_size"], category_confusion=torch.from_numpy(confusion),
                                      attribute_counts=torch.from_numpy(attribute_counts)),
        predictions=predictions,
    )

def load_run(directory : Path) -> RunResult:
    config = TrainConfig.from_dict(json.loads((directory / "config.json").read_text()))
    summary = json.loads((directory / "summary.json").read_text())
    predictions = load_predictions(directory / "predictions.npz") if (directory / "predictions.npz").exists() else None

    with np.load(directory / "metrics.npz") as arrays:
        history = tuple(
            HistoryPoint(report=_report(point, arrays["history_confusions"][i], arrays["history_attribute_counts"][i]),
                         learning_rates=tuple(point["learning_rates"]))
            for i,point in enumerate(summary["history"])
        )
        last = summary["history"][-1]
        final_summary = {**summary["final_validation"], "iteration" : last["iteration"], "samples_seen" : last["samples_seen"], "train_seconds" : last["train_seconds"]}

        return RunResult(
            config=config,
            train_size=summary["train_size"],
            iterations_per_epoch=summary["iterations_per_epoch"],
            eval_every=summary["eval_every"],
            iteration_losses=torch.from_numpy(arrays["iteration_losses"]),
            history=history,
            final=_report(final_summary, arrays["final_confusion"], arrays["final_attribute_counts"], predictions),
        )
