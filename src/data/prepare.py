"""From the raw DeepFashion label files to the fixed split and label space. One code path for the CLI, the notebook and the tests."""
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from src.config import settings
from src.schema import Category,Attribute,ImageRecord,LabelSpace
from src.data.parse import load_raw_records,get_category_map,get_attribute_map
from src.data.dedupe import DedupeReport,load_or_compute_hashes,deduplicate
from src.data.splits import CategorySelection,select_categories,load_or_create_split,split_path,filter_by_split
from src.data.labels import build_label_space

@dataclass(frozen=True,kw_only=True)
class PreparedData:
    root : Path #Folder with the label files and img/
    train_records : list[ImageRecord]
    val_records : list[ImageRecord]
    test_records : list[ImageRecord] #Used once, for the final test table
    space : LabelSpace
    category_map : dict[int,Category]
    attribute_map : dict[int,Attribute]
    hashes : dict[Path,str]
    dedupe_report : DedupeReport
    selection : CategorySelection

    @property
    def records(self) -> list[ImageRecord]:
        return [*self.train_records, *self.val_records, *self.test_records]

def _cap(records : Sequence[ImageRecord], limit : int | None) -> list[ImageRecord]:
    """A fixed random subset of at most `limit` records, in their original order (smoke profile only)."""
    if limit is None or limit >= len(records):
        return list(records)

    kept = sorted(random.Random(settings.SPLIT_SEED).sample(range(len(records)), limit))
    return [records[i] for i in kept]

def prepare_dataset(*, root : Path = settings.DEEP_FASHION_DIR, hashes_path : Path = settings.HASHES_PATH, split_file : Path | None = None,
                    min_val_per_category : int = settings.MIN_VAL_PER_CATEGORY,
                    train_limit : int | None = settings.TRAIN_LIMIT, eval_limit : int | None = settings.EVAL_LIMIT) -> PreparedData:
    """Parse → hash → deduplicate → select categories → split (loaded from the committed file, or created and saved).
    The limits cap each split with a seeded subset; the full profile leaves them as None."""
    raw_records = load_raw_records(root)
    hashes = load_or_compute_hashes(raw_records, root=root, cache_path=hashes_path)
    deduplicated,dedupe_report = deduplicate(raw_records, hashes)

    selection = select_categories(deduplicated, min_val=min_val_per_category)
    category_map,attribute_map = get_category_map(root),get_attribute_map(root)
    space = build_label_space(selection.kept, category_map, attribute_map)

    kept = [record for record in deduplicated if space.has_category(record.category)]
    records = load_or_create_split(kept, fp=split_path() if split_file is None else split_file)

    return PreparedData(
        root=root,
        train_records=_cap(filter_by_split(records, 'train'), train_limit),
        val_records=_cap(filter_by_split(records, 'val'), eval_limit),
        test_records=_cap(filter_by_split(records, 'test'), eval_limit),
        space=space,
        category_map=category_map,
        attribute_map=attribute_map,
        hashes=hashes,
        dedupe_report=dedupe_report,
        selection=selection,
    )
