from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from src.config import settings
from src.schema import ImageExample,LabelSpace
from src.metrics import ClassificationMetrics,MetricAccumulator,Predictions
from src.models.factory import DFResNet
from src.training.loss import LossValues,compute_loss

@dataclass(frozen=True,kw_only=True)
class EvalReport:
    iteration : int #Training iterations completed before this evaluation
    samples_seen : int #Training images processed before this evaluation
    train_seconds : float #Wall time spent training (not evaluating) before this evaluation
    loss : LossValues #Mean over the evaluation set, total and per component
    metrics : ClassificationMetrics
    predictions : Predictions | None = None

    @property
    def eval_size(self) -> int:
        return self.metrics.eval_size

def to_device(batch : ImageExample, device : torch.device) -> ImageExample:
    return ImageExample(*(t.to(device, non_blocking=True) for t in batch))

@torch.no_grad()
def evaluate(model : DFResNet, loader : DataLoader, space : LabelSpace, device : torch.device, *,
             iteration : int = 0, samples_seen : int = 0, train_seconds : float = 0.0,
             keep_predictions : bool = False, keep_probabilities : bool = False) -> EvalReport:
    """Scores the whole loader in eval mode. Losses are averaged per image; metrics are computed once over all images.
    Leaves the model in eval mode: callers that keep training switch it back."""
    model.eval()

    accumulator = MetricAccumulator(space.num_categories, space.num_attributes)
    loss_sums = torch.zeros(3)
    kept : dict[str,list[Tensor]] = {name : [] for name in ("category_targets", "category_predictions", "attribute_targets", "attribute_predictions", "category_probabilities")}

    for batch in loader:
        batch = to_device(batch, device)
        output = model(batch.image)
        loss = compute_loss(output, batch)

        loss_sums += torch.stack([l.detach().float().cpu() for l in loss]) * batch.category.shape[0]

        category_predictions = output.category_logits.argmax(dim=1)
        attribute_predictions = output.attribute_logits.sigmoid() > settings.ATTRIBUTE_THRESHOLD
        accumulator.update(batch.category, category_predictions, batch.attributes, attribute_predictions)

        if keep_predictions:
            kept["category_targets"].append(batch.category.cpu())
            kept["category_predictions"].append(category_predictions.cpu())
            kept["attribute_targets"].append(batch.attributes.bool().cpu())
            kept["attribute_predictions"].append(attribute_predictions.cpu())

            if keep_probabilities:
                kept["category_probabilities"].append(output.category_logits.float().softmax(dim=1).half().cpu())

    metrics = accumulator.result()

    predictions = None
    if keep_predictions:
        predictions = Predictions(**{name : torch.cat(parts) for name,parts in kept.items() if parts})

    return EvalReport(
        iteration=iteration,
        samples_seen=samples_seen,
        train_seconds=train_seconds,
        loss=LossValues(*(loss_sums / metrics.eval_size).tolist()),
        metrics=metrics,
        predictions=predictions,
    )
