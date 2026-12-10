from collections import Counter
from typing import Sequence

import pandas as pd

from src.schema import ImageRecord,LabelSpace,SPLITS
from src.config import MIN_TRAIN_PER_CATEGORY,MIN_EVAL_PER_CATEGORY

def category_distribution(records : Sequence[ImageRecord], space : LabelSpace) -> pd.DataFrame:
    """Images per category in each split, plus each category's share of its split. Rows sorted by training count."""
    counts = {split : Counter(r.category for r in records if r.split == split) for split in SPLITS}

    table = pd.DataFrame(
        {split : [counts[split][cat.index] for cat in space.categories] for split in SPLITS},
        index=pd.Index([cat.name for cat in space.categories], name="category"),
    )

    for split in SPLITS:
        table[f"{split} share"] = table[split] / table[split].sum()

    return table.sort_values("train", ascending=False)

def category_minimum_violations(distribution : pd.DataFrame, *, min_train : int = MIN_TRAIN_PER_CATEGORY, min_eval : int = MIN_EVAL_PER_CATEGORY) -> pd.DataFrame:
    """Categories below the guide's thresholds: fewer than 100 training or 30 val/test examples."""
    too_small = (distribution["train"] < min_train) | (distribution["val"] < min_eval) | (distribution["test"] < min_eval)
    return distribution.loc[too_small, list(SPLITS)]

def attribute_distribution(records : Sequence[ImageRecord], space : LabelSpace) -> pd.DataFrame:
    """Share of each split's images that have each attribute. Rows sorted by training share."""
    counts = {split : Counter(a for r in records if r.split == split for a in r.attributes) for split in SPLITS}
    sizes = Counter(r.split for r in records)

    table = pd.DataFrame(
        {split : [counts[split][attr.index] / sizes[split] for attr in space.attributes] for split in SPLITS},
        index=pd.Index([attr.name for attr in space.attributes], name="attribute"),
    )

    return table.sort_values("train", ascending=False)

def attribute_summary(records : Sequence[ImageRecord], space : LabelSpace) -> pd.DataFrame:
    """Per split: images, mean attributes per image, images with none, and attributes that never occur or occur under 30 times."""
    rows = {}

    for split in SPLITS:
        split_records = [r for r in records if r.split == split]
        counts = Counter(a for r in split_records for a in r.attributes)
        per_image = [len(r.attributes) for r in split_records]

        rows[split] = {
            "images" : len(split_records),
            "attributes per image (mean)" : sum(per_image) / len(split_records),
            "images with no attribute" : sum(n == 0 for n in per_image) / len(split_records),
            "attributes never present" : sum(counts[attr.index] == 0 for attr in space.attributes),
            f"attributes present < {MIN_EVAL_PER_CATEGORY} times" : sum(0 < counts[attr.index] < MIN_EVAL_PER_CATEGORY for attr in space.attributes),
        }

    #One row per split, so each column keeps its own dtype (counts stay integers)
    return pd.DataFrame.from_dict(rows, orient="index")
