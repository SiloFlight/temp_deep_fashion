from typing import Sequence

import torch
from torch import Tensor

from src.schema import Category,Attribute,LabelSpace,RawRecord

def build_label_space(kept_categories : Sequence[int], category_map : dict[int,Category], attribute_map : dict[int,Attribute]) -> LabelSpace:
    """Kept categories become labels 0..C-1 in id order; every attribute is kept."""
    return LabelSpace(
        categories=tuple(category_map[c] for c in sorted(kept_categories)),
        attributes=tuple(attribute_map[a] for a in sorted(attribute_map)),
    )

def encode_category(record : RawRecord, space : LabelSpace) -> Tensor:
    return torch.tensor(space.category_label(record.category), dtype=torch.long)

def encode_attributes(record : RawRecord, space : LabelSpace) -> Tensor:
    """Multi-hot float vector, the target format for binary cross-entropy."""
    label = torch.zeros(space.num_attributes, dtype=torch.float32)
    label[[space.attribute_label(a) for a in record.attributes]] = 1.0
    return label

def encode_records(records : Sequence[RawRecord], space : LabelSpace) -> tuple[Tensor,Tensor]:
    """All labels at once, without loading images: category labels [N] and boolean attribute labels [N, A]."""
    categories = torch.tensor([space.category_label(r.category) for r in records], dtype=torch.long)
    attributes = torch.zeros(len(records), space.num_attributes, dtype=torch.bool)

    for i,record in enumerate(records):
        attributes[i, [space.attribute_label(a) for a in record.attributes]] = True

    return categories,attributes

def decode_attributes(label : Tensor, space : LabelSpace) -> list[str]:
    return [space.attributes[i].name for i in label.nonzero().flatten().tolist()]
