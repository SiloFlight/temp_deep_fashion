from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from src.schema import ImageExample
from src.models.res_net import DFResNet,ModelOutput

class Loss(NamedTuple):
    total : Tensor
    category : Tensor
    attribute : Tensor

class EvalMetrics(NamedTuple):
    category_loss : float
    attribute_loss : float
    category_accuracy : float
    attribute_macro_f1 : float

def create_optimizer(model : DFResNet, *, backbone_lr : float = 1e-4, head_lr : float = 1e-3, weight_decay : float = 1e-4) -> torch.optim.Optimizer:
    """Lower learning rate for the pretrained backbone, higher for the randomly initialized heads."""
    return torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": backbone_lr},
        {"params": model.head_parameters(), "lr": head_lr},
    ], weight_decay=weight_decay)

def to_device(batch : ImageExample, device : torch.device) -> ImageExample:
    return ImageExample(*(t.to(device) for t in batch))

def compute_loss(output : ModelOutput, batch : ImageExample, attribute_loss_weight : float = 1.0) -> Loss:
    #Both losses take raw logits; softmax / sigmoid are applied inside them
    category_loss = F.cross_entropy(output.category_logits, batch.category)
    attribute_loss = F.binary_cross_entropy_with_logits(output.attribute_logits, batch.attributes)

    return Loss(
        total=category_loss + attribute_loss_weight * attribute_loss,
        category=category_loss,
        attribute=attribute_loss
    )

def train_step(model : DFResNet, batch : ImageExample, optimizer : torch.optim.Optimizer, device : torch.device, attribute_loss_weight : float = 1.0) -> Loss:
    batch = to_device(batch, device)

    loss = compute_loss(model(batch.image), batch, attribute_loss_weight)

    optimizer.zero_grad()
    loss.total.backward()
    optimizer.step()

    return Loss(*(l.detach() for l in loss))

def train_one_epoch(model : DFResNet, loader : DataLoader, optimizer : torch.optim.Optimizer, device : torch.device, attribute_loss_weight : float = 1.0) -> list[Loss]:
    """Returns the loss of every iteration, for plotting the training curve."""
    model.train()

    losses = []

    for batch in loader:
        loss = train_step(model, batch, optimizer, device, attribute_loss_weight)
        losses.append(Loss(*(l.item() for l in loss)))

    return losses

@torch.no_grad()
def evaluate(model : DFResNet, loader : DataLoader, device : torch.device, attribute_threshold : float = 0.5) -> EvalMetrics:
    model.eval()

    category_loss_sum = 0.0
    attribute_loss_sum = 0.0
    correct = 0
    total = 0

    #Per-attribute counts summed over the whole loader, so F1 is computed once over all images
    true_positives = None
    false_positives = None
    false_negatives = None

    for batch in loader:
        batch = to_device(batch, device)
        output = model(batch.image)
        loss = compute_loss(output, batch)

        batch_size = batch.category.shape[0]
        category_loss_sum += loss.category.item() * batch_size
        attribute_loss_sum += loss.attribute.item() * batch_size

        correct += (output.category_logits.argmax(dim=1) == batch.category).sum().item()
        total += batch_size

        predicted = output.attribute_logits.sigmoid() > attribute_threshold
        actual = batch.attributes.bool()

        tp = (predicted & actual).sum(dim=0)
        fp = (predicted & ~actual).sum(dim=0)
        fn = (~predicted & actual).sum(dim=0)

        if true_positives is None:
            true_positives,false_positives,false_negatives = tp,fp,fn
        else:
            true_positives += tp
            false_positives += fp
            false_negatives += fn

    #F1 = 2TP / (2TP + FP + FN); an attribute never predicted and never present counts as 0
    denominator = 2 * true_positives + false_positives + false_negatives
    attribute_f1 = torch.where(denominator > 0, 2 * true_positives / denominator.clamp(min=1), 0.0)

    return EvalMetrics(
        category_loss=category_loss_sum / total,
        attribute_loss=attribute_loss_sum / total,
        category_accuracy=correct / total,
        attribute_macro_f1=attribute_f1.float().mean().item()
    )
