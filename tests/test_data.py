from collections import Counter

import torch

from src.data.dataset import DFDataset
from src.data.parse import get_attribute_map,get_category_map,load_raw_records
from src.data.prepare import prepare_dataset
from src.data.splits import split_content_hash
from src.data.dedupe import cross_split_duplicates
from src.data.subsets import shuffle_labels,stratified_fraction
from src.data.transforms import PadToSquare,eval_transforms,train_transforms
from tests.conftest import ATTRIBUTES,CATEGORIES,IMAGES_PER_CATEGORY

def test_parse(synthetic_root):
    records = load_raw_records(synthetic_root)

    assert len(records) == len(CATEGORIES) * IMAGES_PER_CATEGORY + 2
    assert [c.name for c in get_category_map(synthetic_root).values()] == list(CATEGORIES)
    #Names with spaces survive parsing
    assert get_attribute_map(synthetic_root)[0].name == "floral print"
    #Category labels are 1-indexed in the file and 0-indexed in records
    assert {r.category for r in records} == {0, 1, 2}

def test_deduplication(prepared):
    report = prepared.dedupe_report

    assert report.duplicate_groups == 2
    assert report.redundant_copies_removed == 1
    assert report.conflicting_groups == 1
    assert report.conflicting_images_removed == 2
    assert report.num_kept == report.num_images - 3

def test_split_is_stratified_and_disjoint(prepared):
    counts = {split : Counter(r.category for r in records) for split,records in
              (("train", prepared.train_records), ("val", prepared.val_records), ("test", prepared.test_records))}

    for category in range(len(CATEGORIES)):
        assert counts["val"][category] >= 5
        assert abs(counts["val"][category] - counts["test"][category]) <= 1

    assert all(n == 0 for n in cross_split_duplicates(prepared.records, prepared.hashes).values())

def test_split_is_saved_and_reloaded(prepared, synthetic_root):
    again = prepare_dataset(root=synthetic_root, hashes_path=synthetic_root.parent / "hashes.json", split_file=synthetic_root.parent / "split.json.gz",
                            min_val_per_category=5, train_limit=None, eval_limit=None)

    assert split_content_hash(again.records) == split_content_hash(prepared.records)

def test_limits_cap_each_split(synthetic_root):
    capped = prepare_dataset(root=synthetic_root, hashes_path=synthetic_root.parent / "hashes.json", split_file=synthetic_root.parent / "split.json.gz",
                             min_val_per_category=5, train_limit=40, eval_limit=10)

    assert (len(capped.train_records), len(capped.val_records), len(capped.test_records)) == (40, 10, 10)

def test_subsets_and_label_shuffle(prepared):
    half = stratified_fraction(prepared.train_records, 0.5, seed=0)
    assert abs(len(half) - len(prepared.train_records) / 2) <= 1

    shuffled = shuffle_labels(prepared.train_records, seed=0)
    #Same label distribution, different assignment
    assert Counter(r.category for r in shuffled) == Counter(r.category for r in prepared.train_records)
    assert [r.category for r in shuffled] != [r.category for r in prepared.train_records]
    assert [r.path for r in shuffled] == [r.path for r in prepared.train_records]

def test_pad_to_square_keeps_the_whole_image():
    image = torch.zeros(3, 40, 60, dtype=torch.uint8)
    padded = PadToSquare()(image)

    assert padded.shape == (3, 60, 60)
    assert padded[:, 0, 0].tolist() == [255, 255, 255] #White border above
    assert padded[:, 30, 30].tolist() == [0, 0, 0] #Original image in the middle

def test_dataset_examples(prepared):
    for transform in (train_transforms(), eval_transforms()):
        example = DFDataset(prepared.train_records, prepared.space, transform, root=prepared.root)[0]

        assert example.image.shape == (3, 224, 224) and example.image.dtype == torch.float32
        assert example.category.dtype == torch.long
        assert example.attributes.shape == (len(ATTRIBUTES),) and example.attributes.dtype == torch.float32
