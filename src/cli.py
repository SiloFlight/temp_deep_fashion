"""Command-line entry point: `deepfashion <command>` (or `python -m src.cli <command>`).

Typical order on a training machine:
    deepfashion prepare
    deepfashion train r0 label-shuffle seeds data-size depth
    deepfashion select depth
    deepfashion train schedule
    deepfashion select schedule
    deepfashion train scratch
    deepfashion select final
    deepfashion test

Settings are read once at import time, so --profile, --data-dir and --results-dir are applied to the environment
before anything from src is imported.
"""
import argparse
import os
import sys

EXPERIMENTS = ('r0', 'label-shuffle', 'seeds', 'data-size', 'depth', 'schedule', 'scratch')

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="deepfashion", description="DeepFashion milestone 2: data preparation, training, selection and testing.")
    parser.add_argument("--profile", choices=("full", "smoke"), help="Settings profile (default: $DEEPFASHION_PROFILE or full)")
    parser.add_argument("--data-dir", help="Folder containing DeepFashion/ (default: $DEEPFASHION_DATA_DIR or ./data)")
    parser.add_argument("--results-dir", help="Results folder (default: $DEEPFASHION_RESULTS_DIR, ./results or ./results_smoke)")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    parser.add_argument("--num-workers", type=int, help="DataLoader worker processes (default: settings.NUM_WORKERS)")

    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("prepare", help="Hash, deduplicate and split the dataset; check the split against the committed file")

    listing = commands.add_parser("list", help="Show every run of the given experiments (default: all resolvable), with run ids and status")
    listing.add_argument("experiments", nargs="*", choices=EXPERIMENTS)

    training = commands.add_parser("train", help="Train every missing run of the given experiments; saved runs are skipped, checkpoints resumed")
    training.add_argument("experiments", nargs="+", choices=(*EXPERIMENTS, "all-ready"))
    training.add_argument("--seed", type=int, action="append", help="Only these seeds (repeatable)")
    training.add_argument("--only", help="Only the configuration with this name (as shown by `list`)")
    training.add_argument("--dry-run", action="store_true", help="Print what would be trained, without training")

    selecting = commands.add_parser("select", help="Pick an experiment's winner against the noise level and save it to winners.json")
    selecting.add_argument("experiment", choices=("depth", "schedule", "final"))

    commands.add_parser("throughput", help="Measure seconds per training iteration for each architecture on this machine")

    testing = commands.add_parser("test", help="Score R0 and the final model (all seeds) on the test split, once")
    testing.add_argument("--dry-run", action="store_true")

    commands.add_parser("smoke", help="Run the whole pipeline under the smoke profile (minutes)")

    return parser

def _apply_environment(args : argparse.Namespace) -> None:
    profile = "smoke" if args.command == "smoke" else args.profile

    if args.command == "smoke" and args.profile == "full":
        raise SystemExit("`smoke` always uses the smoke profile")

    for variable,value in (("DEEPFASHION_PROFILE", profile), ("DEEPFASHION_DATA_DIR", args.data_dir), ("DEEPFASHION_RESULTS_DIR", args.results_dir)):
        if value is None:
            continue
        if "src.config.settings" in sys.modules and os.environ.get(variable) != value:
            raise SystemExit(f"{variable} must be set before src is imported; run the CLI in a fresh process")
        os.environ[variable] = value

def _device(name : str):
    import torch

    if name == "auto":
        return torch.accelerator.current_accelerator() or torch.device("cpu")
    return torch.device(name)

def _prepare(verbose : bool = True):
    from src.data.prepare import prepare_dataset
    from src.data.splits import split_content_hash,split_path

    prepared = prepare_dataset()

    if verbose:
        report = prepared.dedupe_report
        print(f"Images: {report.num_images:,} listed, {report.num_kept:,} after removing {report.redundant_copies_removed:,} repeats "
              f"and {report.conflicting_images_removed:,} conflicting duplicates")
        print(f"Categories kept: {prepared.space.num_categories}; attributes: {prepared.space.num_attributes}")
        print(f"Split {split_path().name} (content hash {split_content_hash(prepared.records)[:12]}): "
              f"train {len(prepared.train_records):,} · val {len(prepared.val_records):,} · test {len(prepared.test_records):,}")

    return prepared

def _groups(names):
    from src.experiments.registry import resolve,ready_experiments

    names = ready_experiments() if not names or names == ["all-ready"] else names
    resolved = {}

    for name in names:
        try:
            resolved[name] = resolve(name)
        except ValueError as error:
            raise SystemExit(str(error))

    return resolved

def _selected_configs(args):
    """(experiment, configuration name, config) for every requested run, without repeats: R0 appears in several experiments."""
    seen,selected = set(),[]

    for experiment,groups in _groups(args.experiments).items():
        for name,configs in groups.items():
            if args.only and name != args.only:
                continue
            for config in configs:
                if (args.seed and config.seed not in args.seed) or config.run_id in seen:
                    continue
                seen.add(config.run_id)
                selected.append((experiment, name, config))

    return selected

def command_list(args) -> None:
    from src.experiments.runs import run_status

    for experiment,groups in _groups(args.experiments).items():
        print(f"\n{experiment}")
        for name,configs in groups.items():
            for config in configs:
                print(f"    {name:<28} seed {config.seed}  {config.run_id}  {run_status(config)}")

def command_train(args) -> None:
    from src.config import settings
    from src.training.loop import TrainingData,training_records
    from src.experiments.runs import run_or_load,run_status

    selected = _selected_configs(args)
    prepared = _prepare(verbose=False)
    data = TrainingData(train_records=prepared.train_records, val_records=prepared.val_records, space=prepared.space, root=prepared.root)
    device = _device(args.device)
    num_workers = settings.NUM_WORKERS if args.num_workers is None else args.num_workers

    print(f"Profile {settings.PROFILE}, device {device}, results in {settings.RESULTS_DIR}")

    for experiment,name,config in selected:
        records = len(training_records(config, data.train_records))
        print(f"\n[{experiment}] {name}, seed {config.seed}: run {config.run_id} ({run_status(config)}), "
              f"{config.total_iterations(records):,} iterations over {records:,} images")

        if args.dry_run:
            print(f"    {config}")
            continue

        run_or_load(config, data, device=device, num_workers=num_workers)

def command_select(args) -> None:
    from src.config.experiments import DEPTH_INCUMBENT,SCHEDULE_INCUMBENT,seeds
    from src.experiments.registry import final_candidates,resolve,winner
    from src.experiments.runs import require_result
    from src.experiments.selection import noise_level,pick_winner,summarize,write_winner

    prepared = _prepare(verbose=False)

    match args.experiment:
        case 'depth':
            groups,incumbent = resolve('depth'),DEPTH_INCUMBENT
        case 'schedule':
            groups,incumbent = resolve('schedule'),SCHEDULE_INCUMBENT
        case 'final':
            groups,incumbent = final_candidates(),f"schedule: {winner('schedule')}"
        case _:
            raise SystemExit(f"Unknown experiment {args.experiment}")

    r0_runs = [require_result(config, "seeds") for config in seeds()["R0"]]
    noise = noise_level(r0_runs, prepared.space.num_categories)
    smd = noise.smallest_meaningful_difference

    #The command that trains each candidate: final candidates come from the schedule and scratch experiments
    def trained_by(name : str) -> str:
        return name.split(":")[0] if args.experiment == 'final' else args.experiment

    summaries = {name : summarize(name, [require_result(config, trained_by(name)) for config in configs]) for name,configs in groups.items()}
    selection = pick_winner(summaries, incumbent, smd)

    print(f"Smallest meaningful difference {smd:.4f} (R0 seed std {noise.seed_std:.4f}, CI half-width {noise.ci_half_width:.4f})")
    for summary in summaries.values():
        print(f"    {summary.name:<28} score {summary.mean['score']:.4f} ± {summary.std['score']:.4f} over {summary.seeds} seeds, "
              f"{summary.train_minutes:.0f} training minutes")
    print(f"Winner: {selection.winner} ({selection.reason})")

    write_winner(args.experiment, selection)

def command_throughput(args) -> None:
    import pandas as pd
    from src.config import settings
    from src.models.factory import ARCHITECTURES
    from src.training.checks import seconds_per_iteration

    prepared = _prepare(verbose=False)
    device = _device(args.device)
    num_workers = settings.NUM_WORKERS if args.num_workers is None else args.num_workers
    iterations_per_epoch = len(prepared.train_records) // settings.BATCH_SIZE

    rows = {}
    for arch in ARCHITECTURES:
        seconds = seconds_per_iteration(arch, prepared.train_records, prepared.space, device, num_workers=num_workers)
        rows[arch] = {"seconds / iteration" : seconds, "hours / epoch" : seconds * iterations_per_epoch / 3600,
                      f"hours / {settings.EPOCHS:g}-epoch run" : seconds * iterations_per_epoch * settings.EPOCHS / 3600}

    print(f"Device {device}; one epoch is {iterations_per_epoch:,} iterations of {settings.BATCH_SIZE}")
    print(pd.DataFrame.from_dict(rows, orient="index").to_string(float_format=lambda v: f"{v:.3f}"))

def command_test(args) -> None:
    from src.config import settings
    from src.config.experiments import seeds
    from src.experiments.registry import final_group
    from src.experiments.testing import evaluate_on_test

    name,final_configs = final_group()
    configs = {config.run_id : config for config in (*seeds()["R0"], *final_configs)}

    print(f"Test split, once: R0 ({len(seeds()['R0'])} seeds) and the final model '{name}' ({len(final_configs)} seeds)")
    if args.dry_run:
        for config in configs.values():
            print(f"    {config.run_id} {config}")
        return

    prepared = _prepare(verbose=False)
    device = _device(args.device)
    num_workers = settings.NUM_WORKERS if args.num_workers is None else args.num_workers

    for config in configs.values():
        result = evaluate_on_test(config, prepared, device, num_workers=num_workers)
        metrics = result.predictions.metrics(prepared.space.num_categories)
        print(f"    {config.run_id}: category accuracy {metrics.category_accuracy:.4f}, score {metrics.score:.4f}")

def command_smoke(args) -> None:
    """Every stage of the real workflow, under the smoke profile."""
    from src.config import settings

    print(f"Smoke run: results in {settings.RESULTS_DIR}")
    _prepare()

    for step in (["train", "all-ready"], ["select", "depth"], ["train", "schedule"], ["select", "schedule"],
                 ["train", "scratch"], ["select", "final"], ["test"]):
        print(f"\n=== deepfashion {' '.join(step)} ===")
        step_args = _parser().parse_args(["--device", args.device, *(["--num-workers", str(args.num_workers)] if args.num_workers is not None else []), *step])
        COMMANDS[step_args.command](step_args)

    print("\nSmoke run complete")

COMMANDS = {
    "prepare" : lambda args: _prepare(),
    "list" : command_list,
    "train" : command_train,
    "select" : command_select,
    "throughput" : command_throughput,
    "test" : command_test,
    "smoke" : command_smoke,
}

def main(argv : list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    _apply_environment(args)

    try:
        COMMANDS[args.command](args)
    except (ValueError, FileNotFoundError) as error:
        #Expected problems (missing results, winners not selected yet) as one readable line, not a traceback
        raise SystemExit(f"deepfashion {args.command}: {error}")

if __name__ == "__main__":
    main()
