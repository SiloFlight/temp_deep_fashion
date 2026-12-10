"""Error analysis (E9) on saved predictions."""
from dataclasses import dataclass
from typing import Sequence

import pandas as pd
import torch

from src.schema import ImageRecord,LabelSpace
from src.metrics import ClassificationMetrics,Predictions

@dataclass(frozen=True,kw_only=True)
class Confusion:
    true : str
    predicted : str
    count : int
    share_of_true : float #Share of the true category's images predicted as this category

def top_confusions(confusion : torch.Tensor, space : LabelSpace, k : int = 3) -> list[Confusion]:
    """The k largest off-diagonal cells of the confusion matrix (rows true, columns predicted)."""
    off_diagonal = confusion.clone()
    off_diagonal.fill_diagonal_(0)

    counts,flat = off_diagonal.flatten().topk(k)
    num_categories = confusion.shape[0]
    row_totals = confusion.sum(dim=1)

    return [Confusion(true=space.categories[i // num_categories].name, predicted=space.categories[i % num_categories].name,
                      count=int(count), share_of_true=float(count / row_totals[i // num_categories]))
            for count,i in zip(counts.tolist(), flat.tolist())]

def category_table(metrics : ClassificationMetrics, space : LabelSpace) -> pd.DataFrame:
    per_class = metrics.category
    return pd.DataFrame({
        "precision" : per_class.precision.numpy(),
        "recall" : per_class.recall.numpy(),
        "F1" : per_class.f1.numpy(),
        "support" : per_class.support.numpy(),
    }, index=pd.Index([cat.name for cat in space.categories], name="category")).sort_values("F1")

def attribute_table(metrics : ClassificationMetrics, space : LabelSpace) -> pd.DataFrame:
    """Per-attribute precision, recall, F1 and support; attributes without positives in the set are left out."""
    per_class = metrics.attribute
    table = pd.DataFrame({
        "precision" : per_class.precision.numpy(),
        "recall" : per_class.recall.numpy(),
        "F1" : per_class.f1.numpy(),
        "support" : per_class.support.numpy(),
    }, index=pd.Index([attr.name for attr in space.attributes], name="attribute"))

    return table[table["support"] > 0].sort_values("F1", ascending=False)

@dataclass(frozen=True,kw_only=True)
class Mistake:
    record : ImageRecord
    true : str
    predicted : str
    confidence : float #Predicted probability of the wrong category

def confident_mistakes(predictions : Predictions, records : Sequence[ImageRecord], space : LabelSpace, k : int) -> list[Mistake]:
    """The k misclassified images the model was most sure about. records must be in the evaluated order."""
    if predictions.category_probabilities is None:
        raise ValueError("These predictions have no category probabilities (only test predictions keep them)")

    wrong = (predictions.category_predictions != predictions.category_targets).nonzero().flatten()
    confidence = predictions.category_probabilities[wrong, predictions.category_predictions[wrong]].float()
    order = confidence.argsort(descending=True)[:k]

    return [Mistake(record=records[int(wrong[i])], true=space.categories[int(predictions.category_targets[wrong[i]])].name,
                    predicted=space.categories[int(predictions.category_predictions[wrong[i]])].name, confidence=float(confidence[i]))
            for i in order]
