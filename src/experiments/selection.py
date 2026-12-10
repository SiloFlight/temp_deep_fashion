"""Comparing configurations against the noise level (E7) and picking each experiment's winner."""
import json
import statistics
from dataclasses import dataclass, asdict
from functools import cache
from pathlib import Path
from typing import Mapping, Sequence

from src.config import settings
from src.metrics import bootstrap_intervals
from src.models.factory import Architecture,DFResNet,count_trainable_parameters
from src.training.results import RunResult

METRICS = ("score", "category_accuracy", "category_macro_f1", "attribute_macro_f1")

@dataclass(frozen=True,kw_only=True)
class SeedSummary:
    """One configuration over its seeds: mean and standard deviation of each full-validation metric."""
    name : str
    seeds : int
    mean : dict[str,float]
    std : dict[str,float] #0 with a single seed
    train_minutes : float #Mean over seeds (wall time: depends on the machine, shown for information)
    compute : float #Training iterations × trainable parameters, mean over seeds: the machine-independent cost used to break ties

@cache
def _trainable_parameters(arch : Architecture, num_categories : int, num_attributes : int) -> int:
    return count_trainable_parameters(DFResNet(arch=arch, num_categories=num_categories, num_attributes=num_attributes, pretrained=False))

def training_compute(run : RunResult) -> float:
    num_categories = run.final.metrics.category_confusion.shape[0]
    num_attributes = run.final.metrics.attribute_counts.shape[1]
    return run.iterations * _trainable_parameters(run.config.arch, num_categories, num_attributes)

def summarize(name : str, runs : Sequence[RunResult]) -> SeedSummary:
    values = {metric : [getattr(run.final.metrics, metric) for run in runs] for metric in METRICS}

    return SeedSummary(
        name=name,
        seeds=len(runs),
        mean={metric : statistics.fmean(v) for metric,v in values.items()},
        std={metric : statistics.stdev(v) if len(v) > 1 else 0.0 for metric,v in values.items()},
        train_minutes=statistics.fmean(run.final.train_seconds / 60 for run in runs),
        compute=statistics.fmean(training_compute(run) for run in runs),
    )

@dataclass(frozen=True,kw_only=True)
class NoiseLevel:
    seed_std : float #Standard deviation of R0's score over seeds
    ci_half_width : float #Half-width of the 95% bootstrap interval of R0's score (seed 0) on the validation set
    num_categories : int

    @property
    def smallest_meaningful_difference(self) -> float:
        """Guide E7: the larger of twice the seed spread and the confidence-interval half-width."""
        return max(2 * self.seed_std, self.ci_half_width)

def noise_level(r0_runs : Sequence[RunResult], num_categories : int) -> NoiseLevel:
    predictions = r0_runs[0].final.predictions

    if predictions is None:
        raise ValueError("R0's saved result has no validation predictions, so its confidence interval cannot be computed")

    interval = bootstrap_intervals(predictions, num_categories, samples=settings.BOOTSTRAP_SAMPLES, seed=settings.BOOTSTRAP_SEED)["score"]

    return NoiseLevel(seed_std=summarize("R0", r0_runs).std["score"], ci_half_width=interval.half_width, num_categories=num_categories)

@dataclass(frozen=True,kw_only=True)
class Selection:
    winner : str
    reason : str

def pick_winner(summaries : Mapping[str,SeedSummary], incumbent : str, smd : float) -> Selection:
    """A candidate replaces the incumbent only if its mean score is higher by more than the smallest meaningful difference.
    Otherwise it is a tie: a tied candidate wins only if it needs strictly less training compute (iterations × parameters)
    than the incumbent, so equal-cost ties (e.g. schedules) keep the incumbent."""
    current = summaries[incumbent]
    better = [s for s in summaries.values() if s.mean["score"] - current.mean["score"] > smd]

    if better:
        best = max(better, key=lambda s: s.mean["score"])
        return Selection(winner=best.name, reason=f"score {best.mean['score']:.4f} beats {incumbent} ({current.mean['score']:.4f}) by more than {smd:.4f}")

    cheaper = [s for s in summaries.values() if abs(s.mean["score"] - current.mean["score"]) <= smd and s.compute < current.compute]

    if not cheaper:
        return Selection(winner=incumbent, reason=f"no candidate beats {incumbent} by more than {smd:.4f}, and none of the tied ones is cheaper")

    cheapest = min(cheaper, key=lambda s: s.compute)
    return Selection(winner=cheapest.name, reason=f"tied with {incumbent} within {smd:.4f} and cheaper "
                                                  f"({cheapest.compute / current.compute:.0%} of its training compute)")

@dataclass(frozen=True,kw_only=True)
class Crossover:
    iteration : int | None #First evaluation where scratch beats pretrained by more than the difference; None if never
    epoch : float | None
    iterations : tuple[int,...]
    pretrained_mean : tuple[float,...] #Mean validation-subset score over seeds at each evaluation
    scratch_mean : tuple[float,...]

def crossover(pretrained_runs : Sequence[RunResult], scratch_runs : Sequence[RunResult], smd : float) -> Crossover:
    """Experiment 3: where (in training compute) full training from scratch first beats fine-tuning by more than the noise."""
    def mean_scores(runs : Sequence[RunResult]) -> tuple[float,...]:
        return tuple(statistics.fmean(run.history[i].report.metrics.score for run in runs) for i in range(len(runs[0].history)))

    iterations = tuple(p.report.iteration for p in pretrained_runs[0].history)
    pretrained,scratch = mean_scores(pretrained_runs),mean_scores(scratch_runs)

    first = next((it for it,p,s in zip(iterations, pretrained, scratch) if s - p > smd), None)

    return Crossover(
        iteration=first,
        epoch=None if first is None else pretrained_runs[0].epoch_at(first),
        iterations=iterations,
        pretrained_mean=pretrained,
        scratch_mean=scratch,
    )

def winners_path(results_dir : Path | None = None) -> Path:
    return (settings.RESULTS_DIR if results_dir is None else results_dir) / "winners.json"

def read_winners(results_dir : Path | None = None) -> dict[str,dict]:
    fp = winners_path(results_dir)
    return json.loads(fp.read_text()) if fp.exists() else {}

def write_winner(experiment : str, selection : Selection, results_dir : Path | None = None) -> None:
    winners = read_winners(results_dir)
    winners[experiment] = asdict(selection)

    fp = winners_path(results_dir)
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(winners, indent=2))
