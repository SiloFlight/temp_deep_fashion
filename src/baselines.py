"""Trivial baselines (E4). Each uses training labels only and returns per-image predictions for an evaluation split,
so it is scored with the same metrics and confidence intervals as the models."""
from collections import Counter
from typing import Sequence

import torch

from src.schema import ImageRecord,LabelSpace
from src.data.labels import encode_records
from src.metrics import Predictions

def _train_frequencies(train_records : Sequence[ImageRecord], space : LabelSpace) -> tuple[torch.Tensor,torch.Tensor]:
    """Share of training images in each category [C] and with each attribute [A]."""
    category_counts = Counter(space.category_label(r.category) for r in train_records)
    attribute_counts = Counter(space.attribute_label(a) for r in train_records for a in r.attributes)

    n = len(train_records)
    category_freq = torch.tensor([category_counts[i] / n for i in range(space.num_categories)])
    attribute_freq = torch.tensor([attribute_counts[i] / n for i in range(space.num_attributes)])

    return category_freq,attribute_freq

def majority_baseline(train_records : Sequence[ImageRecord], eval_records : Sequence[ImageRecord], space : LabelSpace) -> Predictions:
    """The M1 baseline: the most common training category for every image, and every attribute predicted present."""
    category_freq,_ = _train_frequencies(train_records, space)
    category_targets,attribute_targets = encode_records(eval_records, space)
    n = len(eval_records)

    return Predictions(
        category_targets=category_targets,
        category_predictions=torch.full((n,), int(category_freq.argmax())),
        attribute_targets=attribute_targets,
        attribute_predictions=torch.ones(n, space.num_attributes, dtype=torch.bool),
    )

def random_stratified_baseline(train_records : Sequence[ImageRecord], eval_records : Sequence[ImageRecord], space : LabelSpace, *, seed : int) -> Predictions:
    """Random guessing at training frequencies: categories drawn from the training distribution,
    each attribute present with its training rate. Seeded."""
    category_freq,attribute_freq = _train_frequencies(train_records, space)
    category_targets,attribute_targets = encode_records(eval_records, space)
    generator = torch.Generator().manual_seed(seed)
    n = len(eval_records)

    return Predictions(
        category_targets=category_targets,
        category_predictions=torch.multinomial(category_freq, n, replacement=True, generator=generator),
        attribute_targets=attribute_targets,
        attribute_predictions=torch.rand(n, space.num_attributes, generator=generator) < attribute_freq,
    )
