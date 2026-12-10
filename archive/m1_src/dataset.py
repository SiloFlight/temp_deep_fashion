from functools import cache
from pathlib import Path
from typing import cast,get_args

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.schema import Category,Attribute,ImageRecord,ImageExample,Split
from src.constants import DEEP_FASHION_DIR,NUM_ATTRIBUTES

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
def load_image_records() -> tuple[ImageRecord,...]:
    """Parses all image records. Cached, since the attribute file is slow to read."""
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

    return tuple(records)

def load_split(split : Split) -> list[ImageRecord]:
    return [r for r in load_image_records() if r.split == split]

class DeepFashionDataset(Dataset[ImageExample]):
    def __init__(self,split : Split,transform : T.Transform):
        """transform must convert a PIL image to a fixed-size float tensor, or batches can't be stacked."""
        # TODO: Define split-specific transforms (augmentation for train, deterministic for val/test) once the base model is chosen
        self.split = split
        self.records = load_split(split)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self,i : int) -> ImageExample:
        record = self.records[i]

        with Image.open(DEEP_FASHION_DIR / record.path) as img:
            image = self.transform(img.convert("RGB"))

        attributes = torch.zeros(NUM_ATTRIBUTES,dtype=torch.float32)
        attributes[record.attributes] = 1.0
        
        # To-Do : One-hot encode category, converted attribute into tensor
        return ImageExample(
            image=image,
            category=torch.tensor(record.category,dtype=torch.long),
            attributes=attributes,
        )