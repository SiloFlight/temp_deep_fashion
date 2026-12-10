import random

import numpy as np
import torch

def seed_everything(seed : int) -> None:
    """Seeds Python, NumPy and PyTorch (all devices). Call at the start of every run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def make_generator(seed : int) -> torch.Generator:
    """For DataLoader shuffling and sampling, so data order depends only on the seed."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator

def worker_init_fn(worker_id : int) -> None:
    #Each worker gets a distinct seed derived from the loader's generator
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
