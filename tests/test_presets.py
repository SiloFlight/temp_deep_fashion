"""Each experiment changes one thing relative to its reference, and run ids are stable and distinct."""
import math
from dataclasses import fields

from src.config import settings
from src.config.experiments import R0,SCHEDULES,data_size,depth,label_shuffle,schedule,scratch,seeds
from src.training.run_config import TrainConfig

def _changed(config : TrainConfig, reference : TrainConfig) -> set[str]:
    return {f.name for f in fields(TrainConfig) if getattr(config, f.name) != getattr(reference, f.name)} - {"seed"}

def test_r0_is_the_settings_defaults():
    assert (R0.arch, R0.pretrained, R0.epochs, R0.batch_size) == ('resnet34', True, settings.EPOCHS, settings.BATCH_SIZE)
    assert (R0.backbone_lr, R0.head_lr, R0.scheduler.kind) == (settings.BACKBONE_LR, settings.HEAD_LR, 'fixed')

def test_each_experiment_changes_one_thing():
    assert _changed(label_shuffle()["R0, shuffled labels"][0], R0) == {"shuffle_labels"}
    assert all(_changed(c, R0) == set() for c in seeds()["R0"])
    assert all(_changed(c, R0) <= {"train_fraction"} for group in data_size().values() for c in group)
    assert all(_changed(c, R0) <= {"arch"} for group in depth().values() for c in group)
    assert all(_changed(c, R0) <= {"scheduler"} for group in schedule('resnet34').values() for c in group)

    #Experiment 3: scratch differs from its pretrained counterpart in initialization and learning rates only
    #(head_lr only changes if SCRATCH_LR differs from HEAD_LR)
    groups = scratch('resnet34', 'fixed')
    for pretrained,from_scratch in zip(groups["pretrained (fine-tune)"], groups["scratch (full train)"]):
        assert {"pretrained", "backbone_lr"} <= _changed(from_scratch, pretrained) <= {"pretrained", "backbone_lr", "head_lr"}

def test_shared_runs_have_the_same_id():
    #R0 is also the resnet34 depth run and the fixed-schedule run, so it is trained once
    assert depth()["resnet34"][0].run_id == R0.run_id == schedule('resnet34')['fixed'][0].run_id

def test_run_ids_are_distinct():
    configs = [c for groups in (label_shuffle(), data_size(), depth(), schedule('resnet50'), scratch('resnet18', 'step'))
               for group in groups.values() for c in group]
    unique = {c.run_id : c for c in configs}

    assert len(unique) == len({repr(c) for c in configs})

def test_schedules_hold_only_their_own_parameters():
    assert SCHEDULES['fixed'].step_every_iterations is None and SCHEDULES['fixed'].patience is None
    assert SCHEDULES['step'].patience is None
    assert SCHEDULES['plateau'].step_every_iterations is None

def test_data_size_uses_equal_epochs():
    for group in data_size().values():
        config = group[0]
        n = round(10_000 * config.train_fraction)
        assert config.total_iterations(n) == math.ceil(config.epochs * math.ceil(n / config.batch_size))
