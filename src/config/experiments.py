"""Every training run in the project, built from R0 by changing one field (dataclasses.replace).

Each experiment is a set of groups; a group is one configuration trained with several seeds.
Experiments 2 and 3 build on the winners of the experiments before them (selected with `deepfashion select`).
"""
from dataclasses import replace
from typing import Literal, get_args

from src.config import settings
from src.models.factory import ARCHITECTURES,Architecture
from src.training.run_config import SchedulerConfig,TrainConfig

#Reference run: the M1 recipe (pretrained ResNet34, AdamW, fixed learning rate) on the full M2 data. Every default is in settings.py
R0 = TrainConfig()

ExperimentName = Literal['r0','label-shuffle','seeds','data-size','depth','schedule','scratch']
EXPERIMENT_NAMES : tuple[ExperimentName,...] = get_args(ExperimentName)

#A configuration name -> the same configuration with each seed
Groups = dict[str,tuple[TrainConfig,...]]

SCHEDULES : dict[str,SchedulerConfig] = {
    'fixed' : SchedulerConfig.fixed(),
    'step' : SchedulerConfig.step(), #Multiply the learning rate by STEP_GAMMA every STEP_DECAY_EVERY iterations
    'plateau' : SchedulerConfig.plateau(), #Multiply by PLATEAU_FACTOR after PLATEAU_PATIENCE evaluations without improvement
}

#Defaults each experiment's candidates must beat by more than the smallest meaningful difference
DEPTH_INCUMBENT : Architecture = 'resnet34'
SCHEDULE_INCUMBENT = 'fixed'

def _seeded(config : TrainConfig, seeds : tuple[int,...] = settings.SEEDS) -> tuple[TrainConfig,...]:
    return tuple(replace(config, seed=seed) for seed in seeds)

def r0() -> Groups:
    return {"R0" : (R0,)}

def label_shuffle() -> Groups:
    """E5 part B: R0 trained on shuffled labels should score at chance."""
    return {"R0, shuffled labels" : (replace(R0, shuffle_labels=True),)}

def seeds() -> Groups:
    """E7: R0 with every seed, for the noise level."""
    return {"R0" : _seeded(R0)}

def data_size() -> Groups:
    """E6: R0 on stratified shares of the training split. Same epochs, so smaller shares train for fewer iterations."""
    return {f"{fraction:.0%} of training data" : _seeded(replace(R0, train_fraction=fraction), settings.DATA_SIZE_SEEDS)
            for fraction in settings.DATA_FRACTIONS}

def depth() -> Groups:
    """Experiment 1: the four ResNet depths, pretrained, same epochs (so the same number of iterations)."""
    return {arch : _seeded(replace(R0, arch=arch)) for arch in ARCHITECTURES}

def schedule(arch : Architecture) -> Groups:
    """Experiment 2: learning-rate schedules on the depth winner."""
    return {name : _seeded(replace(R0, arch=arch, scheduler=scheduler)) for name,scheduler in SCHEDULES.items()}

def scratch(arch : Architecture, schedule_name : str) -> Groups:
    """Experiment 3: fine-tuning a pretrained model vs training every weight from random initialization,
    on the depth and schedule winners, for longer. Scratch training uses one learning rate for every parameter."""
    base = replace(R0, arch=arch, scheduler=SCHEDULES[schedule_name], epochs=settings.SCRATCH_EPOCHS)

    return {
        "pretrained (fine-tune)" : _seeded(base),
        "scratch (full train)" : _seeded(replace(base, pretrained=False, backbone_lr=settings.SCRATCH_LR, head_lr=settings.SCRATCH_LR)),
    }

def experiment_groups(name : ExperimentName, *, depth_winner : Architecture | None = None, schedule_winner : str | None = None) -> Groups:
    """The runs of one experiment. Experiments 2 and 3 need the earlier winners."""
    match name:
        case 'r0':
            return r0()
        case 'label-shuffle':
            return label_shuffle()
        case 'seeds':
            return seeds()
        case 'data-size':
            return data_size()
        case 'depth':
            return depth()
        case 'schedule':
            if depth_winner is None:
                raise ValueError("The schedule experiment needs the depth winner: run `deepfashion select depth` first")
            return schedule(depth_winner)
        case 'scratch':
            if depth_winner is None or schedule_winner is None:
                raise ValueError("The scratch experiment needs the depth and schedule winners: run `deepfashion select depth` and `deepfashion select schedule` first")
            return scratch(depth_winner, schedule_winner)
