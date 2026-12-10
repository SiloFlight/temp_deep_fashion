from typing import Callable, Literal, NamedTuple, get_args

from torch import nn, Tensor
from torchvision.models import (ResNet, WeightsEnum, resnet18, resnet34, resnet50, resnet101,
                                ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, ResNet101_Weights)

from src.schema import LabelSpace

Architecture = Literal['resnet18','resnet34','resnet50','resnet101']
ARCHITECTURES : tuple[Architecture,...] = get_args(Architecture)

_BUILDERS : dict[Architecture,tuple[Callable[..., ResNet],WeightsEnum]] = {
    'resnet18' : (resnet18, ResNet18_Weights.DEFAULT),
    'resnet34' : (resnet34, ResNet34_Weights.DEFAULT),
    'resnet50' : (resnet50, ResNet50_Weights.DEFAULT),
    'resnet101' : (resnet101, ResNet101_Weights.DEFAULT),
}

class ModelOutput(NamedTuple):
    category_logits : Tensor # [B, num_categories]
    attribute_logits : Tensor # [B, num_attributes]

class DFResNet(nn.Module):
    """A torchvision ResNet backbone with its ImageNet classifier removed, feeding a category head and an attribute head."""

    def __init__(self, *, arch : Architecture, num_categories : int, num_attributes : int, pretrained : bool):
        super().__init__()

        builder,weights = _BUILDERS[arch]
        self.backbone = builder(weights=weights if pretrained else None)

        #Swap ImageNet's 1000-class layer for Identity so the backbone outputs its pooled features (512 or 2048)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.category_head = nn.Linear(in_features, num_categories)
        self.attribute_head = nn.Linear(in_features, num_attributes)

    def forward(self, image : Tensor) -> ModelOutput:
        features = self.backbone(image)

        return ModelOutput(
            category_logits=self.category_head(features),
            attribute_logits=self.attribute_head(features),
        )

    def backbone_parameters(self) -> list[nn.Parameter]:
        return list(self.backbone.parameters())

    def head_parameters(self) -> list[nn.Parameter]:
        return [*self.category_head.parameters(), *self.attribute_head.parameters()]

def build_model(arch : Architecture, space : LabelSpace, *, pretrained : bool) -> DFResNet:
    return DFResNet(arch=arch, num_categories=space.num_categories, num_attributes=space.num_attributes, pretrained=pretrained)

def count_trainable_parameters(module : nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

def parameter_groups(model : DFResNet, *, backbone_lr : float, head_lr : float) -> list[dict]:
    """Optimizer parameter groups, so the backbone and the new heads can use different learning rates."""
    return [
        {"params" : model.backbone_parameters(), "lr" : backbone_lr, "name" : "backbone"},
        {"params" : model.head_parameters(), "lr" : head_lr, "name" : "heads"},
    ]
