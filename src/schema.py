from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NamedTuple, get_args

from torch import Tensor

Split = Literal['train','val','test']
SPLITS : tuple[Split,...] = get_args(Split)

@dataclass(frozen=True,kw_only=True)
class Category:
    index : int
    cat_type : int
    name : str

@dataclass(frozen=True,kw_only=True)
class Attribute:
    index : int
    attr_type : int
    name : str

@dataclass(frozen=True,kw_only=True)
class RawRecord:
    """One photo as listed in the DeepFashion label files, before any split is assigned."""
    path : Path
    category : int #Original 0-indexed category id
    attributes : tuple[int,...] #Original ids of the attributes this photo has

    @property
    def folder(self) -> str:
        return self.path.parent.name

@dataclass(frozen=True,kw_only=True)
class ImageRecord(RawRecord):
    split : Split

@dataclass(frozen=True,kw_only=True)
class LabelSpace:
    """The categories and attributes the model predicts, in label-index order."""
    categories : tuple[Category,...]
    attributes : tuple[Attribute,...]

    _category_index : dict[int,int] = field(init=False,repr=False,compare=False)
    _attribute_index : dict[int,int] = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_category_index", {cat.index : i for i,cat in enumerate(self.categories)})
        object.__setattr__(self, "_attribute_index", {attr.index : i for i,attr in enumerate(self.attributes)})

    @property
    def num_categories(self) -> int:
        return len(self.categories)

    @property
    def num_attributes(self) -> int:
        return len(self.attributes)

    def category_label(self, category_id : int) -> int:
        return self._category_index[category_id]

    def attribute_label(self, attribute_id : int) -> int:
        return self._attribute_index[attribute_id]

    def has_category(self, category_id : int) -> bool:
        return category_id in self._category_index

class ImageExample(NamedTuple):
    image : Tensor
    category : Tensor
    attributes : Tensor
