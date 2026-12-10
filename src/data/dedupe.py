import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Sequence

from src.schema import RawRecord,ImageRecord,Split,SPLITS
from src.config import DEEP_FASHION_DIR,HASHES_PATH,HASH_THREADS

@dataclass(frozen=True,kw_only=True)
class DedupeReport:
    num_images : int
    duplicate_groups : int #Sets of 2+ byte-identical files
    redundant_copies_removed : int #Extra copies dropped from groups whose labels agree
    conflicting_groups : int #Identical files with different labels
    conflicting_images_removed : int #Every image of a conflicting group is dropped

    @property
    def num_kept(self) -> int:
        return self.num_images - self.redundant_copies_removed - self.conflicting_images_removed

def _hash_file(fp : Path) -> str:
    with open(fp, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()

def load_or_compute_hashes(records : Sequence[RawRecord], *, root : Path = DEEP_FASHION_DIR, cache_path : Path = HASHES_PATH) -> dict[Path,str]:
    """MD5 of every image file, cached to JSON so the 3 GB of images are read only once."""
    cached : dict[str,str] = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    missing = [record.path for record in records if str(record.path) not in cached]

    if missing:
        #Hashing is I/O bound, so threads overlap the file reads
        with ThreadPoolExecutor(max_workers=HASH_THREADS) as pool:
            for path,digest in zip(missing, pool.map(lambda p: _hash_file(root / p), missing)):
                cached[str(path)] = digest

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached))

    return {record.path : cached[str(record.path)] for record in records}

def deduplicate(records : Sequence[RawRecord], hashes : dict[Path,str]) -> tuple[list[RawRecord],DedupeReport]:
    """Run before splitting. Identical files with identical labels keep one copy; identical files with different labels are all dropped."""
    groups : dict[str,list[RawRecord]] = defaultdict(list)

    for record in records:
        groups[hashes[record.path]].append(record)

    dropped : set[Path] = set()
    duplicate_groups = redundant = conflicting_groups = conflicting_images = 0

    for group in groups.values():
        if len(group) == 1:
            continue

        duplicate_groups += 1
        group = sorted(group, key=lambda r: str(r.path))

        if len({(r.category, r.attributes) for r in group}) == 1:
            redundant += len(group) - 1
            dropped.update(r.path for r in group[1:])
        else:
            conflicting_groups += 1
            conflicting_images += len(group)
            dropped.update(r.path for r in group)

    report = DedupeReport(
        num_images=len(records),
        duplicate_groups=duplicate_groups,
        redundant_copies_removed=redundant,
        conflicting_groups=conflicting_groups,
        conflicting_images_removed=conflicting_images,
    )

    return [record for record in records if record.path not in dropped],report

def _by_split(records : Sequence[ImageRecord], key) -> dict[Split,set]:
    values : dict[Split,set] = {split : set() for split in SPLITS}

    for record in records:
        values[record.split].add(key(record))

    return values

def cross_split_duplicates(records : Sequence[ImageRecord], hashes : dict[Path,str]) -> dict[tuple[Split,Split],int]:
    """Number of file hashes present in both splits of each pair. Should be 0 after deduplication."""
    split_hashes = _by_split(records, lambda r: hashes[r.path])
    return {(a,b) : len(split_hashes[a] & split_hashes[b]) for a,b in combinations(SPLITS, 2)}

def cross_split_folders(records : Sequence[ImageRecord]) -> dict[tuple[Split,Split],int]:
    """Number of folders with photos in both splits of each pair."""
    split_folders = _by_split(records, lambda r: r.folder)
    return {(a,b) : len(split_folders[a] & split_folders[b]) for a,b in combinations(SPLITS, 2)}
