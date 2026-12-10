import hashlib
import json
import math
from dataclasses import dataclass, field, asdict
from typing import Literal

from src.config import settings
from src.models.factory import Architecture

SchedulerKind = Literal['fixed','step','plateau']

@dataclass(frozen=True,kw_only=True)
class SchedulerConfig:
    """Only the parameters of the chosen kind are set; the rest stay None, so they don't enter the run id."""
    kind : SchedulerKind = 'fixed'
    step_every_iterations : int | None = None #'step': iterations between decays
    gamma : float | None = None #'step' and 'plateau': factor the learning rate is multiplied by
    patience : int | None = None #'plateau': evaluations without improvement before decaying

    def __post_init__(self):
        required = {'fixed' : (), 'step' : ('step_every_iterations', 'gamma'), 'plateau' : ('gamma', 'patience')}[self.kind]
        missing = [name for name in required if getattr(self, name) is None]
        unused = [name for name in ('step_every_iterations', 'gamma', 'patience') if name not in required and getattr(self, name) is not None]

        if missing or unused:
            raise ValueError(f"'{self.kind}' schedule: missing {missing}, unused {unused}")

    @classmethod
    def fixed(cls) -> "SchedulerConfig":
        return cls(kind='fixed')

    @classmethod
    def step(cls, every_iterations : int = settings.STEP_DECAY_EVERY, gamma : float = settings.STEP_GAMMA) -> "SchedulerConfig":
        return cls(kind='step', step_every_iterations=every_iterations, gamma=gamma)

    @classmethod
    def plateau(cls, patience : int = settings.PLATEAU_PATIENCE, factor : float = settings.PLATEAU_FACTOR) -> "SchedulerConfig":
        return cls(kind='plateau', gamma=factor, patience=patience)

@dataclass(frozen=True,kw_only=True)
class TrainConfig:
    """Everything that determines a training run's result. run_id is a hash of these fields,
    so two runs with the same config share saved results. Defaults are R0 (see src/config/settings.py)."""
    arch : Architecture = 'resnet34'
    pretrained : bool = True
    epochs : float = settings.EPOCHS #Iterations are derived from the training records: epochs × (records // batch_size)
    batch_size : int = settings.BATCH_SIZE
    backbone_lr : float = settings.BACKBONE_LR
    head_lr : float = settings.HEAD_LR
    weight_decay : float = settings.WEIGHT_DECAY
    scheduler : SchedulerConfig = field(default_factory=SchedulerConfig)
    evals_per_epoch : int = settings.EVALS_PER_EPOCH
    eval_subset_size : int = settings.EVAL_SUBSET_SIZE #Validation images scored during training; the full set is scored once at the end
    seed : int = 0 #Initialization of the heads (and backbone when not pretrained), data order, augmentation
    train_fraction : float = 1.0 #Stratified share of the training split, for the data-size curve
    shuffle_labels : bool = False #Label-shuffle control

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values : dict) -> "TrainConfig":
        return cls(**{**values, "scheduler" : SchedulerConfig(**values["scheduler"])})

    @property
    def run_id(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def iterations_per_epoch(self, num_records : int) -> int:
        #The last batch of each epoch is partial, so every record is seen once per epoch
        return math.ceil(num_records / self.batch_size)

    def total_iterations(self, num_records : int) -> int:
        return math.ceil(self.epochs * self.iterations_per_epoch(num_records))

    def eval_every(self, num_records : int) -> int:
        return max(1, self.iterations_per_epoch(num_records) // self.evals_per_epoch)
