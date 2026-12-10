"""Resolves experiment names to concrete runs, using the winners saved in results/winners.json.
Shared by the CLI and the notebook, so both see exactly the same run ids."""
from pathlib import Path
from typing import cast

from src.config.experiments import EXPERIMENT_NAMES,ExperimentName,Groups,experiment_groups,schedule,scratch
from src.models.factory import Architecture
from src.experiments.selection import read_winners

def winner(experiment : str, results_dir : Path | None = None) -> str | None:
    selection = read_winners(results_dir).get(experiment)
    return None if selection is None else selection["winner"]

def resolve(name : ExperimentName, results_dir : Path | None = None) -> Groups:
    depth_winner = winner('depth', results_dir)
    return experiment_groups(name, depth_winner=cast(Architecture, depth_winner) if depth_winner else None,
                             schedule_winner=winner('schedule', results_dir))

def ready_experiments(results_dir : Path | None = None) -> list[ExperimentName]:
    """Experiments whose prerequisites (earlier winners) are already selected."""
    ready = []

    for name in EXPERIMENT_NAMES:
        try:
            resolve(name, results_dir)
            ready.append(name)
        except ValueError:
            pass

    return ready

def final_candidates(results_dir : Path | None = None) -> Groups:
    """The best 2-epoch configuration (depth and schedule winners) against the longer experiment-3 runs."""
    depth_winner,schedule_winner = winner('depth', results_dir),winner('schedule', results_dir)

    if depth_winner is None or schedule_winner is None:
        raise ValueError("The final selection needs the depth and schedule winners")

    arch = cast(Architecture, depth_winner)
    candidates = {f"schedule: {schedule_winner}" : schedule(arch)[schedule_winner]}
    candidates.update({f"scratch: {name}" : configs for name,configs in scratch(arch, schedule_winner).items()})

    return candidates

def final_group(results_dir : Path | None = None) -> tuple[str,tuple]:
    """The best M2 configuration, as selected by `deepfashion select final`."""
    name = winner('final', results_dir)

    if name is None:
        raise ValueError("No final model selected yet: run `deepfashion select final`")

    candidates = final_candidates(results_dir)

    if name not in candidates:
        raise ValueError(f"The saved final model '{name}' is not among the current candidates (the depth or schedule winner changed): "
                         f"run `deepfashion select final` again")

    return name,candidates[name]
