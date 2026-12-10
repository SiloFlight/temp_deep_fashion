import random
from dataclasses import replace
from typing import Sequence

import numpy as np
from sklearn.model_selection import train_test_split

from src.schema import ImageRecord

def stratified_fraction(records : Sequence[ImageRecord], fraction : float, *, seed : int) -> list[ImageRecord]:
    """A category-stratified share of the records, for the data-size learning curve. Order is preserved."""
    if fraction >= 1:
        return list(records)

    indices = np.arange(len(records))
    kept,_ = train_test_split(indices, train_size=fraction, stratify=[r.category for r in records], random_state=seed)
    kept = set(kept.tolist())

    return [record for i,record in enumerate(records) if i in kept]

def shuffle_labels(records : Sequence[ImageRecord], *, seed : int) -> list[ImageRecord]:
    """Label-shuffle control: permutes (category, attributes) pairs across records.
    The label distribution is unchanged; the link between an image and its labels is broken."""
    labels = [(r.category, r.attributes) for r in records]
    random.Random(seed).shuffle(labels)

    return [replace(record, category=category, attributes=attributes) for record,(category,attributes) in zip(records, labels)]
