import numpy as np
import torch
from sklearn.metrics import f1_score

from src.baselines import majority_baseline,random_stratified_baseline
from src.metrics import Predictions,bootstrap_intervals

def _random_predictions(n : int = 600, num_categories : int = 5, num_attributes : int = 20, seed : int = 0) -> Predictions:
    g = torch.Generator().manual_seed(seed)
    targets = torch.randint(0, num_categories, (n,), generator=g)
    noisy = torch.randint(0, num_categories, (n,), generator=g)
    attribute_targets = torch.rand(n, num_attributes, generator=g) < 0.15

    return Predictions(
        category_targets=targets,
        category_predictions=torch.where(torch.rand(n, generator=g) < 0.6, targets, noisy),
        attribute_targets=attribute_targets,
        attribute_predictions=attribute_targets ^ (torch.rand(n, num_attributes, generator=g) < 0.1),
    )

def test_metrics_match_sklearn():
    predictions = _random_predictions()
    metrics = predictions.metrics(5)

    assert np.isclose(metrics.category_accuracy, (predictions.category_predictions == predictions.category_targets).float().mean().item())
    assert np.isclose(metrics.category_macro_f1, f1_score(predictions.category_targets, predictions.category_predictions, average="macro"))

    #Attribute macro-F1: mean over attributes with at least one positive, an unscored attribute counting as 0
    per_attribute = f1_score(predictions.attribute_targets.numpy(), predictions.attribute_predictions.numpy(), average=None, zero_division=0)
    supported = predictions.attribute_targets.numpy().sum(axis=0) > 0
    assert np.isclose(metrics.attribute_macro_f1, per_attribute[supported].mean())

def test_bootstrap_interval_contains_the_estimate():
    predictions = _random_predictions()
    metrics = predictions.metrics(5)
    intervals = bootstrap_intervals(predictions, 5, samples=200, seed=0)

    for name,value in (("category accuracy", metrics.category_accuracy), ("category macro-F1", metrics.category_macro_f1),
                       ("attribute macro-F1", metrics.attribute_macro_f1), ("score", metrics.score)):
        assert intervals[name].low <= value <= intervals[name].high
        assert 0 < intervals[name].half_width < 0.2

def test_baselines(prepared):
    majority = majority_baseline(prepared.train_records, prepared.val_records, prepared.space).metrics(prepared.space.num_categories)
    #Every attribute predicted present: recall 1 for every attribute that occurs
    assert majority.attribute.recall[majority.attribute.support > 0].min().item() == 1.0
    assert int((majority.predicted_category_counts > 0).sum()) == 1

    random_metrics = random_stratified_baseline(prepared.train_records, prepared.val_records, prepared.space, seed=0).metrics(prepared.space.num_categories)
    assert random_metrics.eval_size == len(prepared.val_records)
