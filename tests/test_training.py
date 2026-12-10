import json

import torch

from src.training.loop import TrainingData,train
from src.training.run_config import TrainConfig
from src.training.sampling import IterationBatchSampler
from src.experiments.runs import load_result,run_dir,run_or_load,run_status,weights_dir

CPU = torch.device("cpu")

#Tiny, from random weights (no download), 2 evaluations per epoch
CONFIG = TrainConfig(arch='resnet18', pretrained=False, epochs=1, batch_size=16, evals_per_epoch=2, eval_subset_size=16)

def _data(prepared) -> TrainingData:
    return TrainingData(train_records=prepared.train_records, val_records=prepared.val_records, space=prepared.space, root=prepared.root)

def test_sampler_resumes_on_the_same_batches():
    full = list(IterationBatchSampler(100, 16, 20, seed=3))
    resumed = list(IterationBatchSampler(100, 16, 20, seed=3, start_iteration=8))

    assert full[8:] == resumed
    assert full[0] != full[7] #Reshuffled at the epoch boundary (7 batches per epoch)

def test_sampler_epoch_covers_every_sample_once():
    epoch = list(IterationBatchSampler(100, 16, 7, seed=3))

    assert [len(b) for b in epoch] == [16] * 6 + [4] #Partial last batch
    assert sorted(i for b in epoch for i in b) == list(range(100))

def test_iterations_follow_epochs():
    assert CONFIG.total_iterations(100) == 7 #ceil(100 / 16)
    assert TrainConfig(epochs=2, batch_size=16).total_iterations(100) == 14
    assert TrainConfig(epochs=0.5, batch_size=16).total_iterations(100) == 4
    assert CONFIG.eval_every(100) == 3

def test_run_is_saved_reloaded_and_not_retrained(prepared, tmp_path):
    data = _data(prepared)
    result = run_or_load(CONFIG, data, device=CPU, num_workers=0, results_dir=tmp_path, log=None)

    assert run_status(CONFIG, tmp_path) == 'done'
    assert result.iterations == CONFIG.total_iterations(len(prepared.train_records))
    assert [p.report.iteration for p in result.history][0] == 0
    assert result.final.eval_size == len(prepared.val_records)

    #Committable files hold no weights; weights sit in their own folder
    assert sorted(p.name for p in run_dir(CONFIG, tmp_path).iterdir()) == ["config.json", "metrics.npz", "predictions.npz", "summary.json"]
    assert (weights_dir(CONFIG, tmp_path) / "final_model.pt").exists()
    assert not (weights_dir(CONFIG, tmp_path) / "checkpoint.pt").exists()
    final = json.loads((run_dir(CONFIG, tmp_path) / "summary.json").read_text())["final_validation"]
    assert list(final["category_f1"]) == [cat.name for cat in prepared.space.categories]
    assert final["attribute_f1"] and all(0 <= f1 <= 1 for f1 in final["attribute_f1"].values())

    loaded = load_result(CONFIG, tmp_path)
    assert loaded is not None and loaded.config == CONFIG
    assert torch.equal(loaded.iteration_losses, result.iteration_losses)
    assert torch.equal(loaded.final.metrics.category_confusion, result.final.metrics.category_confusion)
    assert loaded.final.predictions is not None and result.final.predictions is not None
    assert torch.equal(loaded.final.predictions.attribute_predictions, result.final.predictions.attribute_predictions)

    logs = []
    run_or_load(CONFIG, data, device=CPU, num_workers=0, results_dir=tmp_path, log=logs.append)
    assert logs == [f"Loaded saved run {CONFIG.run_id}"]

def test_training_resumes_from_a_checkpoint(prepared, tmp_path):
    data = _data(prepared)
    checkpoint = tmp_path / "checkpoint.pt"

    first,_ = train(CONFIG, data, device=CPU, num_workers=0, checkpoint_path=checkpoint, log=None)

    logs = []
    longer = TrainConfig(**{**CONFIG.to_dict(), "epochs" : 2, "scheduler" : CONFIG.scheduler})
    second,_ = train(longer, data, device=CPU, num_workers=0, checkpoint_path=checkpoint, log=logs.append)

    assert logs[0].startswith(f"Resumed from iteration {first.iterations}")
    assert second.iterations == 2 * first.iterations
    assert torch.equal(second.iteration_losses[:first.iterations], first.iteration_losses)
