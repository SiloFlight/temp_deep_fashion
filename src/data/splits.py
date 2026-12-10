import gzip
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.model_selection import train_test_split

from src.schema import RawRecord,ImageRecord,Split,SPLITS
from src.config import SPLITS_DIR,SPLIT_SEED,SPLIT_VERSION,VAL_FRACTION,TEST_FRACTION,MIN_VAL_PER_CATEGORY

@dataclass(frozen=True,kw_only=True)
class CategorySelection:
    kept : tuple[int,...] #Original category ids, ascending
    dropped : tuple[int,...]
    min_images : int #Smallest total count that still gives MIN_VAL_PER_CATEGORY validation images
    counts : dict[int,int] #Images per category, over all (deduplicated) records

def select_categories(records : Sequence[RawRecord], *, val_fraction : float = VAL_FRACTION, min_val : int = MIN_VAL_PER_CATEGORY) -> CategorySelection:
    """Keeps categories that a stratified split would give at least min_val validation images."""
    counts = Counter(record.category for record in records)
    min_images = math.ceil(min_val / val_fraction)

    return CategorySelection(
        kept=tuple(sorted(c for c,n in counts.items() if n >= min_images)),
        dropped=tuple(sorted(c for c,n in counts.items() if n < min_images)),
        min_images=min_images,
        counts=dict(counts),
    )

def create_split(records : Sequence[RawRecord], *, seed : int = SPLIT_SEED, val_fraction : float = VAL_FRACTION, test_fraction : float = TEST_FRACTION) -> list[ImageRecord]:
    """Stratified by category: train vs the rest, then the rest into val and test."""
    indices = np.arange(len(records))
    categories = np.array([record.category for record in records])

    train_idx,rest_idx = train_test_split(indices, test_size=val_fraction + test_fraction, stratify=categories, random_state=seed)
    val_idx,test_idx = train_test_split(rest_idx, test_size=test_fraction / (val_fraction + test_fraction), stratify=categories[rest_idx], random_state=seed)

    assignment : dict[int,Split] = {}
    for split,split_idx in zip(SPLITS, (train_idx, val_idx, test_idx)):
        assignment.update({int(i) : split for i in split_idx})

    #Keep label-file order, so the record list is independent of how sklearn orders its output
    return [ImageRecord(path=r.path, category=r.category, attributes=r.attributes, split=assignment[i]) for i,r in enumerate(records)]

def split_content_hash(records : Sequence[ImageRecord]) -> str:
    """Changes if any photo moves split or the photo set changes."""
    lines = sorted(f"{record.split} {record.path}" for record in records)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()

def split_path(version : str = SPLIT_VERSION) -> Path:
    return SPLITS_DIR / f"split_{version}.json.gz"

def save_split(records : Sequence[ImageRecord], fp : Path, *, seed : int) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    #Gzipped and written with a fixed mtime, so the committed file only changes when the split does
    with gzip.GzipFile(fp, "wb", mtime=0) as f:
        f.write(json.dumps({
        "seed" : seed,
        "content_hash" : split_content_hash(records),
        "splits" : {split : [str(r.path) for r in records if r.split == split] for split in SPLITS},
    }).encode())

def load_split(fp : Path, records : Sequence[RawRecord]) -> list[ImageRecord]:
    """Reattaches the saved split assignment to the parsed records and checks nothing changed."""
    with gzip.open(fp, "rt") as f:
        saved = json.load(f)

    assignment : dict[str,Split] = {path : split for split in SPLITS for path in saved["splits"][split]}
    split_records = [ImageRecord(path=r.path, category=r.category, attributes=r.attributes, split=assignment[str(r.path)])
                     for r in records if str(r.path) in assignment]

    if len(split_records) != len(assignment):
        raise ValueError(f"{fp} lists {len(assignment)} photos but only {len(split_records)} were found in the label files")

    if split_content_hash(split_records) != saved["content_hash"]:
        raise ValueError(f"Split in {fp} does not match its saved content hash")

    return split_records

def load_or_create_split(records : Sequence[RawRecord], *, seed : int = SPLIT_SEED, fp : Path | None = None) -> list[ImageRecord]:
    """records should already be deduplicated and restricted to the kept categories."""
    fp = split_path() if fp is None else fp

    if fp.exists():
        return load_split(fp, records)

    split_records = create_split(records, seed=seed)
    save_split(split_records, fp, seed=seed)

    return split_records

def filter_by_split(records : Sequence[ImageRecord], split : Split) -> list[ImageRecord]:
    return [record for record in records if record.split == split]
