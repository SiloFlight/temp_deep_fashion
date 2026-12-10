from functools import cache
from pathlib import Path

from src.schema import Category,Attribute,RawRecord
from src.config import DEEP_FASHION_DIR

def _read_descriptor_file(fp : Path) -> list[tuple[str,int]]:
    """(name, type) per line of a list_*_cloth.txt file. Names can contain spaces, so only the last token is split off."""
    with open(fp) as f:
        #Discard the count and column header lines
        descriptors = f.readlines()[2:]

    return [(name,int(type_)) for name,type_ in (line.rsplit(maxsplit=1) for line in descriptors)]

def get_category_map(root : Path = DEEP_FASHION_DIR) -> dict[int,Category]:
    descriptors = _read_descriptor_file(root / "list_category_cloth.txt")
    return {i : Category(index=i,cat_type=cat_type,name=name) for i,(name,cat_type) in enumerate(descriptors)}

def get_attribute_map(root : Path = DEEP_FASHION_DIR) -> dict[int,Attribute]:
    descriptors = _read_descriptor_file(root / "list_attr_cloth.txt")
    return {i : Attribute(index=i,attr_type=attr_type,name=name) for i,(name,attr_type) in enumerate(descriptors)}

def _read_label_file(fp : Path) -> dict[Path,list[str]]:
    """Maps each image path to the remaining tokens on its line."""
    with open(fp) as f:
        f.readline() #Consume image count
        f.readline() #Consume column header

        labels = {}

        for line in f:
            path,*values = line.split()
            labels[Path(path)] = values

        return labels

@cache
def load_raw_records(root : Path = DEEP_FASHION_DIR) -> tuple[RawRecord,...]:
    """Every labelled photo, in label-file order. DeepFashion's own partition file is not used: M2 draws its own split."""
    categories = _read_label_file(root / "list_category_img.txt")
    attributes = _read_label_file(root / "list_attr_img.txt")

    return tuple(
        RawRecord(
            path=path,
            category=int(category) - 1, #Label file is 1-indexed
            attributes=tuple(i for i,v in enumerate(attributes[path]) if v == "1"),
        )
        for path,(category,) in categories.items()
    )
