import torch
from torch import Tensor

def create_category_label(category : int, index_map : dict[int,int]) -> Tensor:
    return torch.tensor(index_map[category], dtype=torch.long)

def create_attribute_label(attributes : list[int], index_map : dict[int,int]) -> Tensor:
    label = torch.zeros(len(index_map), dtype=torch.float32)
    kept = torch.tensor([index_map[i] for i in attributes if i in index_map], dtype=torch.long)
    label[kept] = 1.0
    return label
