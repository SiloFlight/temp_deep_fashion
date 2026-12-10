"""The test split, used once at the end: final models are scored and their predictions saved, so the results table
and error analysis come from saved files. Nothing here feeds back into model selection."""
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd
import torch

from src.config import settings
from src.metrics import Predictions,bootstrap_intervals
from src.data.prepare import PreparedData
from src.training.evaluate import evaluate
from src.training.loop import eval_loader
from src.training.loss import LossValues
from src.training.run_config import TrainConfig
from src.experiments.runs import load_model
from src.experiments.storage import metric_summary,per_class_summary,save_predictions,load_predictions

@dataclass(frozen=True,kw_only=True)
class TestResult:
    config : TrainConfig
    loss : LossValues
    predictions : Predictions #Includes category probabilities, for the mistake gallery

def test_dir(config : TrainConfig, results_dir : Path | None = None) -> Path:
    return (settings.RESULTS_DIR if results_dir is None else results_dir) / "test" / config.run_id

def load_test_result(config : TrainConfig, results_dir : Path | None = None) -> TestResult | None:
    directory = test_dir(config, results_dir)

    if not (directory / "summary.json").exists():
        return None

    summary = json.loads((directory / "summary.json").read_text())
    return TestResult(config=config, loss=LossValues(**summary["loss"]), predictions=load_predictions(directory / "predictions.npz"))

def require_test_result(config : TrainConfig, results_dir : Path | None = None) -> TestResult:
    result = load_test_result(config, results_dir)

    if result is None:
        raise FileNotFoundError(f"No test result for run {config.run_id}. Produce it with `deepfashion test` (profile {settings.PROFILE}).")

    return result

def evaluate_on_test(config : TrainConfig, prepared : PreparedData, device : torch.device, *,
                     num_workers : int = settings.NUM_WORKERS, results_dir : Path | None = None) -> TestResult:
    """Scores a trained run on the test split and saves the result; a saved result is returned without re-scoring."""
    saved = load_test_result(config, results_dir)
    if saved is not None:
        return saved

    model = load_model(config, prepared.space, device, results_dir)
    report = evaluate(model, eval_loader(prepared.test_records, prepared.space, root=prepared.root, num_workers=num_workers), prepared.space, device,
                      keep_predictions=True, keep_probabilities=True)
    assert report.predictions is not None

    directory = test_dir(config, results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps({"run_id" : config.run_id, "loss" : report.loss._asdict(), **metric_summary(report.metrics),
                                                         **per_class_summary(report.metrics, prepared.space)}, indent=2))
    save_predictions(report.predictions, directory / "predictions.npz")

    return TestResult(config=config, loss=report.loss, predictions=report.predictions)

TABLE_METRICS = {"category accuracy" : "category_accuracy", "category macro-F1" : "category_macro_f1",
                 "attribute macro-F1" : "attribute_macro_f1", "score" : "score"}

def test_table(rows : Mapping[str,Sequence[Predictions]], num_categories : int) -> pd.DataFrame:
    """One row per model: each metric as mean ± std over seeds, with the 95% bootstrap interval of the first seed."""
    table = {}

    for name,seed_predictions in rows.items():
        metrics = [p.metrics(num_categories) for p in seed_predictions]
        intervals = bootstrap_intervals(seed_predictions[0], num_categories, samples=settings.BOOTSTRAP_SAMPLES, seed=settings.BOOTSTRAP_SEED)

        row = {"seeds" : len(metrics)}
        for label,attribute in TABLE_METRICS.items():
            values = [getattr(m, attribute) for m in metrics]
            spread = f" ± {statistics.stdev(values):.4f}" if len(values) > 1 else ""
            row[label] = f"{statistics.fmean(values):.4f}{spread}"
            row[f"{label} 95% CI"] = f"[{intervals[label].low:.4f}, {intervals[label].high:.4f}]"

        table[name] = row

    return pd.DataFrame.from_dict(table, orient="index")
