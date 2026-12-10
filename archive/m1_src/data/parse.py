from pathlib import Path
from typing import cast,get_args
from functools import cache

from torchvision.io import decode_image,ImageReadMode

from src.schema import Category,Attribute,ImageRecord,Split
from src.constants import DEEP_FASHION_DIR

def get_category_map() -> dict[int,Category]:
    fp = DEEP_FASHION_DIR / "list_category_cloth.txt"
    
    with open(fp) as f:
        #Discard header lines
        category_descriptors = f.readlines()[2:]
        
        category_map = {}
        
        for i in range(len(category_descriptors)):
            line = category_descriptors[i]
            
            split_line = line.split()
            
            name,cat_type = split_line[0], int(split_line[-1].strip())
            
            category_map[i] = Category(index=i,cat_type=cat_type,name=name)
        
        return category_map
    
    return {}

def get_attribute_map() -> dict[int,Attribute]:
    fp = DEEP_FASHION_DIR / "list_attr_cloth.txt"

    with open(fp) as f:
        #Discard header lines
        attribute_descriptors = f.readlines()[2:]

        attribute_map = {}

        for i in range(len(attribute_descriptors)):
            line = attribute_descriptors[i]

            #Names can contain spaces (e.g. "abstract chevron"), so only split off the last token
            name,attr_type = line.rsplit(maxsplit=1)

            attribute_map[i] = Attribute(index=i,attr_type=int(attr_type),name=name)

        return attribute_map
    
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
def load_image_records() -> list[ImageRecord]:
    splits = _read_label_file(DEEP_FASHION_DIR / "list_eval_partition.txt")
    categories = _read_label_file(DEEP_FASHION_DIR / "list_category_img.txt")
    attributes = _read_label_file(DEEP_FASHION_DIR / "list_attr_img.txt")

    records = []

    for path,(split,) in splits.items():
        if split not in get_args(Split):
            raise ValueError(f"Unknown split {split!r} for {path}")

        records.append(ImageRecord(
            split=cast(Split,split),
            path=path,
            category=int(categories[path][0]) - 1, #Label file is 1-indexed
            attributes=[i for i,v in enumerate(attributes[path]) if v == "1"],
        ))

    return records

