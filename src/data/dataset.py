from pathlib import Path
from typing import Callable, Sequence

from torch import Tensor
from torch.utils.data import Dataset
from torchvision.io import decode_image,ImageReadMode

from src.schema import ImageRecord,ImageExample,LabelSpace
from src.config import DEEP_FASHION_DIR
from src.data.labels import encode_category,encode_attributes

class DFDataset(Dataset[ImageExample]):
    """Built on a list of records; any filtering, subsetting or label shuffling happens to the records before this."""

    def __init__(self, records : Sequence[ImageRecord], space : LabelSpace, transform : Callable[[Tensor],Tensor] | None = None, *, root : Path = DEEP_FASHION_DIR):
        self.records = list(records)
        self.space = space
        self.transform = transform
        self.root = root

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index : int) -> ImageExample:
        record = self.records[index]
        image = decode_image(str(self.root / record.path), mode=ImageReadMode.RGB)

        return ImageExample(
            image=image if self.transform is None else self.transform(image),
            category=encode_category(record, self.space),
            attributes=encode_attributes(record, self.space),
        )
