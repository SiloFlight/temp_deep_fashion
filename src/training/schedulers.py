from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler,StepLR,ReduceLROnPlateau

from src.training.run_config import SchedulerConfig

def _required[T](value : T | None) -> T:
    #SchedulerConfig.__post_init__ guarantees the parameters of the chosen kind are set
    assert value is not None
    return value

class LearningRateSchedule:
    """One interface for the three schedules: step_iteration() runs after every optimizer step,
    step_evaluation(score) after every validation evaluation. Each schedule reacts to only one of them."""

    def __init__(self, config : SchedulerConfig, optimizer : Optimizer):
        self.config = config
        self.optimizer = optimizer

        self._iteration_scheduler : LRScheduler | None = None
        self._plateau_scheduler : ReduceLROnPlateau | None = None

        match config.kind:
            case 'fixed':
                pass
            case 'step':
                #Fixed decay every step_every_iterations iterations
                self._iteration_scheduler = StepLR(optimizer, step_size=_required(config.step_every_iterations), gamma=_required(config.gamma))
            case 'plateau':
                #Decays when the validation score has not improved for `patience` evaluations
                self._plateau_scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=_required(config.gamma), patience=_required(config.patience))

    def step_iteration(self) -> None:
        if self._iteration_scheduler is not None:
            self._iteration_scheduler.step()

    def step_evaluation(self, score : float) -> None:
        if self._plateau_scheduler is not None:
            self._plateau_scheduler.step(score)

    def learning_rates(self) -> list[float]:
        return [group["lr"] for group in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        scheduler = self._iteration_scheduler or self._plateau_scheduler
        return {} if scheduler is None else scheduler.state_dict()

    def load_state_dict(self, state : dict) -> None:
        scheduler = self._iteration_scheduler or self._plateau_scheduler
        if scheduler is not None:
            scheduler.load_state_dict(state)
