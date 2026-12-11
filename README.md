# DeepFashion: category and attribute prediction

Team SiCK (Kason, Sasha, Chloe), Deep Learning course project.

Given one shop photo of a clothing item, predict its category (26 classes) and which of DeepFashion's 1,000 attributes it has, using ResNets (18/34/50/101) and two linear heads.

- `notebooks/SiCK_milestone2.ipynb`: the Milestone 2 notebook. It only **loads** saved results and never trains.
- `SiCK_milestone2.pdf`: the Milestone 2 report.
- `src/`: all code. Every setting is in `src/config/settings.py`; every training run is defined in `src/config/experiments.py`.

## Setup

```bash
git clone <repo-url> && cd Deep_Fashion_Project
python3.12 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"        # installs the `deepfashion` command, pytest and jupyter
pytest -q                      # ~2 minutes on CPU, no dataset or download needed
```

Tested with Python 3.12, torch 2.14.1, torchvision 0.29.1, scikit-learn 1.9.1, pandas 3.1.2.

**Pretrained weights:** the ImageNet weights are downloaded by torchvision on first use and cached in `~/.cache/torch/hub/checkpoints`.

## Dataset

The DeepFashion dataset is not in the repository and should be acquired through proper channels. Once acquired, the following should be arranged as follows in `data/DeepFashion`

```
data/DeepFashion/
    img/                       # the image folders
    list_category_cloth.txt
    list_category_img.txt
    list_attr_cloth.txt
    list_attr_img.txt
```

To store the data elsewhere, set `DEEPFASHION_DATA_DIR` to the folder that contains `DeepFashion/`.

`deepfashion prepare` hashes every image (cached in `data/hashes.json`), removes duplicates, and loads the committed split `splits/split_v1.json.gz`. The split's content hash is checked, so training is done on a fixed split.

## Training

All training goes through the `deepfashion` command (or `python -m src.cli`). Runs are identified by a hash of their config, saved under `results/runs/<run id>/`, and never retrained. An interrupted run resumes from its checkpoint.

```bash
deepfashion prepare                                    # dataset summary and split check
deepfashion throughput                                 # seconds per iteration on this machine
deepfashion list                                       # every run, its id and status
deepfashion train r0 label-shuffle seeds data-size depth
deepfashion select depth                               # experiment 1 winner -> results/winners.json
deepfashion train schedule
deepfashion select schedule                            # experiment 2 winner
deepfashion train scratch
deepfashion select final                               # best M2 configuration
deepfashion test                                       # test split, once, for R0 and the final model
```

- **Useful options:** `--device cuda|mps|cpu`, `--num-workers N`, `--seed S` and `--only NAME` (train a subset), `--dry-run`.
- **Smoke run:** `deepfashion smoke` runs every step above under the *smoke* profile (tiny data, a few iterations per run, results in `results_smoke/`). It takes about 15 minutes and checks that the whole pipeline works on a machine.

### Training

Each run writes only to its own `results/runs/<run id>/` folder (plus `results/weights/<run id>/`). The `select` steps need all runs of the experiment they select from. Alternatively, point `DEEPFASHION_RESULTS_DIR` at one shared folder.

### Results

`results/runs/`, `results/test/` and `results/winners.json` store JSON summaries of the training plus compressed prediction over the validation set for notebook computations. Everythign except `test` works using results stored in the repo.

## Notebook

```bash
jupyter notebook notebooks/SiCK_milestone2.ipynb
```

The notebook loads results from `results/` (or `DEEPFASHION_RESULTS_DIR`). A cell whose run is missing stops with the `deepfashion` command that produces it.

## Notes / To-Do
- Add DF disclaimers and acknowledgements
- Omits usual softmax layer for a FC layer
