from pathlib import Path

from dataclasses import dataclass
from typing import Literal, NamedTuple

from torch import Tensor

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

Split = Literal['train','val','test']

@dataclass(frozen=True,kw_only=True)
class ImageRecord:
    split : Split
    path : Path
    category : int 
    attributes : list[int]

class ImageExample(NamedTuple):
    image : Tensor 
    category : Tensor 
    attributes : Tensor

