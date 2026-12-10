from typing import NamedTuple

import torch
from torch import nn, Tensor
from torchvision.models import resnet34, ResNet34_Weights
from torchvision.transforms import v2 as T

WEIGHTS = ResNet34_Weights.DEFAULT

class ModelOutput(NamedTuple):
    category_logits : Tensor # [B, num_categories]
    attribute_logits : Tensor # [B, num_attributes]

class DFResNet(nn.Module):
    """ImageNet-pretrained ResNet34 backbone with a category head and an attribute head."""

    def __init__(self, *, num_categories : int, num_attributes : int, pretrained : bool = True):
        super().__init__()

        self.backbone = resnet34(weights=WEIGHTS if pretrained else None)

        #Swap ImageNet's 1000-class layer for Identity so the backbone outputs its 512-d features
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.category_head = nn.Linear(in_features, num_categories)
        self.attribute_head = nn.Linear(in_features, num_attributes)

    def forward(self, image : Tensor) -> ModelOutput:
        features = self.backbone(image)

        return ModelOutput(
            category_logits=self.category_head(features),
            attribute_logits=self.attribute_head(features)
        )

    def head_parameters(self) -> list[nn.Parameter]:
        return [*self.category_head.parameters(), *self.attribute_head.parameters()]

def train_transforms() -> T.Transform:
    """Expects a uint8 [3,H,W] tensor (from decode_image). Light augmentation, then ImageNet normalization."""
    return T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=WEIGHTS.transforms().mean, std=WEIGHTS.transforms().std),
    ])

def eval_transforms() -> T.Transform:
    """Deterministic: resize to 256, center crop 224, ImageNet normalization."""
    return WEIGHTS.transforms()
