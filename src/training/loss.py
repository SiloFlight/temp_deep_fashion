from typing import NamedTuple

import torch.nn.functional as F
from torch import Tensor

from src.schema import ImageExample
from src.models.factory import ModelOutput

class LossBreakdown(NamedTuple):
    total : Tensor
    category : Tensor
    attribute : Tensor

class LossValues(NamedTuple):
    """LossBreakdown as plain floats, for logging and saving."""
    total : float
    category : float
    attribute : float

def compute_loss(output : ModelOutput, batch : ImageExample) -> LossBreakdown:
    """Cross-entropy on the category plus binary cross-entropy averaged over attributes, equal weight.
    Both take raw logits; softmax and sigmoid are applied inside them."""
    category_loss = F.cross_entropy(output.category_logits, batch.category)
    attribute_loss = F.binary_cross_entropy_with_logits(output.attribute_logits, batch.attributes)

    return LossBreakdown(total=category_loss + attribute_loss, category=category_loss, attribute=attribute_loss)
