from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.axes import Axes
from torch import Tensor
from torchvision.io import decode_image,ImageReadMode

from src.schema import ImageExample,LabelSpace
from src.config import DEEP_FASHION_DIR,EXAMPLE_GRID_SIZE
from src.data.labels import decode_attributes
from src.data.transforms import denormalize
from src.training.checks import OverfitLogEntry
from src.training.results import RunResult
from src.experiments.errors import Mistake
from src.experiments.selection import Crossover,SeedSummary

PRIMARY_COLOR = "#2a78d6"
SECONDARY_COLOR = "#e8743b"
GRID_COLOR = "#e0e0e0"

def style_axes(ax : Axes, grid_axis : str = "y") -> None:
    ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

def show_image_grid(images : Sequence[Tensor], titles : Sequence[str], *, ncols : int = 4, suptitle : str = "", tile_size : float = 2.6) -> None:
    """images are [3,H,W], uint8 or float in [0,1]."""
    nrows = -(-len(images) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * tile_size, nrows * (tile_size + 0.5)), squeeze=False)

    for ax in axes.flat:
        ax.axis("off")

    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(image.permute(1, 2, 0)) # [C,H,W] -> [H,W,C] for matplotlib
        ax.set_title(title, fontsize=8)

    fig.suptitle(suptitle)
    fig.tight_layout()
    plt.show()

def show_files(paths : Sequence[Path], titles : Sequence[str], *, root : Path = DEEP_FASHION_DIR, ncols : int = 8, suptitle : str = "") -> None:
    images = [decode_image(str(root / path), mode=ImageReadMode.RGB) for path in paths]
    show_image_grid(images, titles, ncols=ncols, suptitle=suptitle, tile_size=1.8)

def show_batch(batch : ImageExample, space : LabelSpace, *, count : int = EXAMPLE_GRID_SIZE, max_attributes : int = 3, suptitle : str = "") -> None:
    """Shows a batch exactly as the loader returns it, with normalization undone for display and labels decoded to names."""
    titles = []

    for category,attributes in zip(batch.category[:count], batch.attributes[:count]):
        names = decode_attributes(attributes, space)
        shown = ", ".join(names[:max_attributes]) + (f" +{len(names) - max_attributes}" if len(names) > max_attributes else "")
        titles.append(f"{space.categories[int(category)].name}\n{shown or '(no attributes)'}")

    show_image_grid([denormalize(image) for image in batch.image[:count]], titles, suptitle=suptitle)

def plot_category_counts(distribution : pd.DataFrame, split : str = "train") -> None:
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(distribution) + 1))

    ax.barh(distribution.index[::-1], distribution[split][::-1], color=PRIMARY_COLOR, height=0.7)
    ax.set_xscale("log")
    ticks = [t for t in (300, 1000, 3000, 10000, 30000, 100000) if t <= distribution[split].max() * 1.5]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_xticks([], minor=True)
    ax.set_xlabel(f"{split} images (log scale)")
    ax.set_title(f"Images per category ({split} split)")
    style_axes(ax, grid_axis="x")

    fig.tight_layout()
    plt.show()

def plot_attribute_frequencies(distribution : pd.DataFrame, split : str = "train") -> None:
    """Share of images with each attribute, sorted from most to least common: shows how long the tail is."""
    shares = distribution[split].sort_values(ascending=False).to_numpy()

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(range(1, len(shares) + 1), shares, color=PRIMARY_COLOR, linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("Attribute rank (most to least common)")
    ax.set_ylabel(f"Share of {split} images")
    ax.set_title(f"Attribute frequency, all {len(shares)} attributes ({split} split)")
    style_axes(ax)

    fig.tight_layout()
    plt.show()

def moving_average(values : Tensor, window : int) -> Tensor:
    """Trailing mean over the last `window` values (fewer at the start)."""
    cumulative = values.double().cumsum(dim=0)
    shifted = torch.cat([torch.zeros(window), cumulative[:-window]]) if len(values) > window else torch.zeros(len(values))
    counts = torch.arange(1, len(values) + 1).clamp(max=window)
    return ((cumulative - shifted[:len(values)]) / counts).float()

def plot_learning_curves(result : RunResult, *, title : str = "") -> None:
    """Training loss per iteration (faint) with its moving average over one evaluation interval, and validation-subset
    loss at each evaluation, for the total, category and attribute losses."""
    window = result.eval_every
    val_iterations = [p.report.iteration for p in result.history]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    for ax, column, name in zip(axes, range(3), ("Total loss", "Category loss", "Attribute loss")):
        training = result.iteration_losses[:, column]
        validation = [p.report.loss[column] for p in result.history]

        ax.plot(training, color=PRIMARY_COLOR, linewidth=1, alpha=0.2)
        ax.plot(moving_average(training, window), color=PRIMARY_COLOR, linewidth=2, label=f"Training ({window}-iteration moving average)")
        ax.plot(val_iterations, validation, color=SECONDARY_COLOR, linewidth=2, marker="o", markersize=5,
                label=f"Validation ({result.history[0].report.eval_size:,}-image subset)")

        ax.set_title(name)
        ax.set_xlabel("Iteration")
        ax.legend(frameon=False)
        style_axes(ax)

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()

def plot_prediction_distribution(predicted_counts : Tensor, true_counts : Tensor, space : LabelSpace, *, title : str) -> None:
    """Share of predictions per category against the true share: a model collapsed onto one class shows one tall bar."""
    predicted = predicted_counts.double() / predicted_counts.sum()
    actual = true_counts.double() / true_counts.sum()
    order = actual.argsort(descending=True)
    positions = torch.arange(len(order)).double()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(positions - 0.2, actual[order], width=0.4, color=PRIMARY_COLOR, label="True share")
    ax.bar(positions + 0.2, predicted[order], width=0.4, color=SECONDARY_COLOR, label="Predicted share")

    ax.set_xticks(positions, [space.categories[int(i)].name for i in order], rotation=45, ha="right")
    ax.set_ylabel("Share of images")
    ax.set_title(title)
    ax.legend(frameon=False)
    style_axes(ax)

    fig.tight_layout()
    plt.show()

def plot_overfit_log(log : Sequence[OverfitLogEntry]) -> None:
    steps = [entry.step for entry in log]

    fig, (loss_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(12, 4))

    loss_ax.plot(steps, [entry.loss.total for entry in log], color=PRIMARY_COLOR, linewidth=2, marker="o", markersize=5)
    loss_ax.set_yscale("log")
    loss_ax.set_title("Total loss on the batch (log scale)")

    accuracy_ax.plot(steps, [entry.category_accuracy for entry in log], color=PRIMARY_COLOR, linewidth=2, marker="o", markersize=5)
    accuracy_ax.set_ylim(0, 1.05)
    accuracy_ax.set_title("Category accuracy on the batch")

    for ax in (loss_ax, accuracy_ax):
        ax.set_xlabel("Step")
        style_axes(ax)

    fig.tight_layout()
    plt.show()

def plot_confusion_matrix(confusion : Tensor, space : LabelSpace, *, title : str) -> None:
    """Row-normalized: each row shows where one true category's images went. Single-hue scale, darker = larger share."""
    shares = confusion.double() / confusion.sum(dim=1, keepdim=True).clamp(min=1)
    names = [cat.name for cat in space.categories]

    fig, ax = plt.subplots(figsize=(11, 9.5))
    image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Share of the true category's images")

    fig.tight_layout()
    plt.show()

def plot_attribute_f1_histogram(f1 : Sequence[float], *, title : str) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(f1, bins=40, range=(0, 1), color=PRIMARY_COLOR, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Attribute F1")
    ax.set_ylabel("Attributes")
    ax.set_title(title)
    style_axes(ax)

    fig.tight_layout()
    plt.show()

def show_mistakes(mistakes : Sequence[Mistake], *, suptitle : str) -> None:
    images = [decode_image(str(DEEP_FASHION_DIR / m.record.path), mode=ImageReadMode.RGB) for m in mistakes]
    titles = [f"true {m.true}\npredicted {m.predicted} ({m.confidence:.0%})" for m in mistakes]
    show_image_grid(images, titles, suptitle=suptitle)

def plot_data_size_curve(train_sizes : Sequence[int], scores : Sequence[float], *, baseline : float, title : str) -> None:
    """Validation score against the number of training images, log-scale x (guide E6)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_sizes, scores, color=PRIMARY_COLOR, linewidth=2, marker="o", markersize=8, label="R0")
    ax.axhline(baseline, color=GRID_COLOR, linewidth=1.5, linestyle="--", label="Best trivial baseline")

    ax.set_xscale("log")
    ax.set_xticks(list(train_sizes), [f"{n:,}" for n in train_sizes])
    ax.set_xticks([], minor=True)
    ax.set_xlabel("Training images (log scale)")
    ax.set_ylabel("Validation score")
    ax.set_title(title)
    ax.legend(frameon=False)
    style_axes(ax)

    fig.tight_layout()
    plt.show()

def plot_crossover(crossover : Crossover, *, iterations_per_epoch : int, title : str) -> None:
    """Experiment 3: mean validation-subset score over seeds, fine-tuning vs training from scratch."""
    epochs = [it / iterations_per_epoch for it in crossover.iterations]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(epochs, crossover.pretrained_mean, color=PRIMARY_COLOR, linewidth=2, marker="o", markersize=5, label="Pretrained (fine-tune)")
    ax.plot(epochs, crossover.scratch_mean, color=SECONDARY_COLOR, linewidth=2, marker="o", markersize=5, label="Scratch (full train)")

    if crossover.epoch is not None:
        ax.axvline(crossover.epoch, color=GRID_COLOR, linewidth=1.5, linestyle="--", label=f"Scratch ahead beyond noise (epoch {crossover.epoch:.2f})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation-subset score")
    ax.set_title(title)
    ax.legend(frameon=False)
    style_axes(ax)

    fig.tight_layout()
    plt.show()

def plot_seed_scores(groups : dict[str,Sequence[float]], summaries : dict[str,SeedSummary], *, smd : float, title : str) -> None:
    """One row per configuration: each seed's validation score as a dot and the mean as a bar,
    with the incumbent's mean ± smallest meaningful difference shaded by the caller's choice of first group."""
    names = list(groups)

    fig, ax = plt.subplots(figsize=(8, 0.6 * len(names) + 1.5))
    first = summaries[names[0]].mean["score"]
    ax.axvspan(first - smd, first + smd, color=GRID_COLOR, alpha=0.6, label=f"{names[0]} ± smallest meaningful difference")

    for row,name in enumerate(names):
        ax.scatter(groups[name], [row] * len(groups[name]), color=PRIMARY_COLOR, s=40, zorder=3)
        ax.plot([summaries[name].mean["score"]] * 2, [row - 0.3, row + 0.3], color=PRIMARY_COLOR, linewidth=2.5, zorder=3)

    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Validation score (dots: seeds, bar: mean)")
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right")
    style_axes(ax, grid_axis="x")

    fig.tight_layout()
    plt.show()
