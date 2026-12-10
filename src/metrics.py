"""Metric computations shared by the baselines and model evaluation. Pure functions on tensors."""
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from src.config import settings

@dataclass(frozen=True,kw_only=True)
class PerClass:
    """Per-class precision, recall, F1 and support (number of true examples). All [K] tensors."""
    precision : Tensor
    recall : Tensor
    f1 : Tensor
    support : Tensor

    def macro_f1(self) -> float:
        """Mean F1 over classes with at least one true example; a class never present cannot be scored."""
        scored = self.support > 0
        return self.f1[scored].mean().item() if scored.any() else 0.0

    @property
    def num_scored(self) -> int:
        return int((self.support > 0).sum())

def _safe_divide(numerator : Tensor, denominator : Tensor) -> Tensor:
    return torch.where(denominator > 0, numerator / denominator.clamp(min=1), 0.0)

def per_class_from_counts(tp : Tensor, fp : Tensor, fn : Tensor) -> PerClass:
    """F1 = 2TP / (2TP + FP + FN); a class never predicted and never present scores 0."""
    tp,fp,fn = tp.double(),fp.double(),fn.double()

    return PerClass(
        precision=_safe_divide(tp, tp + fp),
        recall=_safe_divide(tp, tp + fn),
        f1=_safe_divide(2 * tp, 2 * tp + fp + fn),
        support=(tp + fn).long(),
    )

def confusion_matrix(targets : Tensor, predictions : Tensor, num_classes : int) -> Tensor:
    """[C, C] counts; rows are true classes, columns predicted classes."""
    flat = targets.long() * num_classes + predictions.long()
    return torch.bincount(flat.cpu(), minlength=num_classes**2).reshape(num_classes, num_classes)

def per_class_from_confusion(confusion : Tensor) -> PerClass:
    tp = confusion.diag()
    return per_class_from_counts(tp, confusion.sum(dim=0) - tp, confusion.sum(dim=1) - tp)

@dataclass(frozen=True,kw_only=True)
class ClassificationMetrics:
    """Category and attribute metrics over one evaluation set."""
    eval_size : int
    category_confusion : Tensor #[C, C]
    attribute_counts : Tensor #[3, A]: true positives, false positives, false negatives

    @property
    def category(self) -> PerClass:
        return per_class_from_confusion(self.category_confusion)

    @property
    def attribute(self) -> PerClass:
        return per_class_from_counts(*self.attribute_counts)

    @property
    def category_accuracy(self) -> float:
        return (self.category_confusion.diag().sum() / self.category_confusion.sum()).item()

    @property
    def category_macro_f1(self) -> float:
        return self.category.macro_f1()

    @property
    def attribute_macro_f1(self) -> float:
        return self.attribute.macro_f1()

    @property
    def score(self) -> float:
        """Model-selection score: mean of category and attribute macro-F1."""
        return (self.category_macro_f1 + self.attribute_macro_f1) / 2

    @property
    def predicted_category_counts(self) -> Tensor:
        """How often each category was predicted, to spot collapse onto one class."""
        return self.category_confusion.sum(dim=0)

class MetricAccumulator:
    """Sums confusion and attribute counts batch by batch, so metrics are computed once over the whole set."""

    def __init__(self, num_categories : int, num_attributes : int):
        self.num_categories = num_categories
        self.confusion = torch.zeros(num_categories, num_categories, dtype=torch.long)
        self.attribute_counts = torch.zeros(3, num_attributes, dtype=torch.long)
        self.size = 0

    def update(self, category_targets : Tensor, category_predictions : Tensor, attribute_targets : Tensor, attribute_predictions : Tensor) -> None:
        """Category tensors are [B] class indices; attribute tensors are [B, A] booleans."""
        self.confusion += confusion_matrix(category_targets, category_predictions, self.num_categories)

        actual,predicted = attribute_targets.bool(),attribute_predictions.bool()
        self.attribute_counts += torch.stack([
            (predicted & actual).sum(dim=0),
            (predicted & ~actual).sum(dim=0),
            (~predicted & actual).sum(dim=0),
        ]).cpu()

        self.size += category_targets.shape[0]

    def result(self) -> ClassificationMetrics:
        return ClassificationMetrics(eval_size=self.size, category_confusion=self.confusion.clone(), attribute_counts=self.attribute_counts.clone())

@dataclass(frozen=True,kw_only=True)
class Predictions:
    """Per-image outputs of a model or baseline, in the order of the evaluated records."""
    category_targets : Tensor # [N] long
    category_predictions : Tensor # [N] long
    attribute_targets : Tensor # [N, A] bool
    attribute_predictions : Tensor # [N, A] bool
    category_probabilities : Tensor | None = None # [N, C] float16; kept for the error gallery

    @property
    def size(self) -> int:
        return self.category_targets.shape[0]

    def metrics(self, num_categories : int) -> ClassificationMetrics:
        accumulator = MetricAccumulator(num_categories, self.attribute_targets.shape[1])
        accumulator.update(self.category_targets, self.category_predictions, self.attribute_targets, self.attribute_predictions)
        return accumulator.result()

def proportion_ci(p : float, n : int, z : float = settings.CI_Z) -> tuple[float,float]:
    """95% confidence interval for a proportion such as accuracy: p ± z·sqrt(p(1-p)/n)."""
    half_width = z * math.sqrt(p * (1 - p) / n)
    return p - half_width, p + half_width

def _batched_macro_f1(tp : Tensor, fp : Tensor, fn : Tensor) -> Tensor:
    """Macro-F1 per row of [B, K] count tensors, over classes with support in that row."""
    denominator = 2 * tp + fp + fn
    f1 = torch.where(denominator > 0, 2 * tp / denominator.clamp(min=1e-12), 0.0)
    scored = (tp + fn) > 0
    return (f1 * scored).sum(dim=1) / scored.sum(dim=1).clamp(min=1)

@dataclass(frozen=True,kw_only=True)
class Interval:
    low : float
    high : float

    @property
    def half_width(self) -> float:
        return (self.high - self.low) / 2

def bootstrap_intervals(predictions : Predictions, num_categories : int, *, samples : int, seed : int, level : float = 0.95, chunk : int = 100) -> dict[str,Interval]:
    """Percentile bootstrap intervals for accuracy, both macro-F1s and the score, resampling images with replacement.
    Each resample is a vector of multinomial counts per image, so the counts are weighted sums instead of copies:
    confusion via index_add, attribute counts via a sparse matmul."""
    n = predictions.size
    generator = torch.Generator().manual_seed(seed)

    confusion_index = predictions.category_targets.long() * num_categories + predictions.category_predictions.long()
    actual,predicted = predictions.attribute_targets.bool(),predictions.attribute_predictions.bool()

    #[A, N] sparse indicator matrices: images are columns, so counts = indicators @ weights
    indicators = [m.T.float().to_sparse() for m in (predicted & actual, predicted & ~actual, ~predicted & actual)]

    values : dict[str,list[Tensor]] = {"category accuracy" : [], "category macro-F1" : [], "attribute macro-F1" : [], "score" : []}

    for start in range(0, samples, chunk):
        size = min(chunk, samples - start)
        #How many times each image is drawn in each resample: [size, N]
        draws = torch.randint(0, n, (size, n), generator=generator) + torch.arange(size).unsqueeze(1) * n
        weights = torch.bincount(draws.flatten(), minlength=size * n).reshape(size, n).float()

        confusion = torch.zeros(size, num_categories**2).index_add_(1, confusion_index, weights).reshape(size, num_categories, num_categories)
        category_tp = confusion.diagonal(dim1=1, dim2=2)
        category_f1 = _batched_macro_f1(category_tp, confusion.sum(dim=1) - category_tp, confusion.sum(dim=2) - category_tp)

        tp,fp,fn = (torch.sparse.mm(indicator, weights.T).T for indicator in indicators)
        attribute_f1 = _batched_macro_f1(tp, fp, fn)

        values["category accuracy"].append(category_tp.sum(dim=1) / n)
        values["category macro-F1"].append(category_f1)
        values["attribute macro-F1"].append(attribute_f1)
        values["score"].append((category_f1 + attribute_f1) / 2)

    tail = (1 - level) / 2
    intervals = {}
    for name,parts in values.items():
        quantiles = torch.quantile(torch.cat(parts).double(), torch.tensor([tail, 1 - tail], dtype=torch.float64))
        intervals[name] = Interval(low=quantiles[0].item(), high=quantiles[1].item())

    return intervals
