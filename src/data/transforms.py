import torch
from torch import Tensor
from torchvision.transforms import v2 as T
from torchvision.transforms.v2 import functional as F

from src.config import IMAGE_SIZE,CROP_SCALE,PAD_FILL

#ImageNet statistics, which the pretrained ResNet weights expect. Scratch models use them too, so inputs match across runs
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

class PadToSquare:
    """Pads a [C,H,W] image to a centred square with a constant colour.
    Without it, a center crop cuts the top and bottom off tall photos and slices side-by-side photos in half."""

    def __init__(self, fill : int = PAD_FILL):
        self.fill = fill

    def __call__(self, image : Tensor) -> Tensor:
        height,width = image.shape[-2:]
        side = max(height, width)
        left,top = (side - width) // 2, (side - height) // 2

        return F.pad(image, [left, top, side - width - left, side - height - top], fill=self.fill)

def train_transforms() -> T.Transform:
    """Expects a uint8 [3,H,W] tensor from decode_image. Pad to square, random crop and flip, then normalization."""
    return T.Compose([
        PadToSquare(),
        T.RandomResizedCrop(IMAGE_SIZE, scale=CROP_SCALE, antialias=True),
        T.RandomHorizontalFlip(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def eval_transforms() -> T.Transform:
    """Deterministic: pad to square and resize, so the whole image is kept, then normalization."""
    return T.Compose([
        PadToSquare(),
        T.Resize(IMAGE_SIZE, antialias=True),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def denormalize(image : Tensor) -> Tensor:
    """For display only: undoes Normalize, giving values in [0,1]. Works on [3,H,W] or [B,3,H,W]."""
    mean = torch.tensor(IMAGENET_MEAN, device=image.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image.device).view(-1, 1, 1)
    return (image * std + mean).clamp(0, 1)
