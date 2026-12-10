"""Every constant the project uses. Run configs are built from these in src/config/experiments.py.

Two profiles, chosen with the DEEPFASHION_PROFILE environment variable (or `deepfashion --profile`):
- full: the real experiments.
- smoke: the same pipeline shrunk to minutes, for checking that everything runs. See the override block at the end.
"""
import os
from pathlib import Path
from typing import Literal, cast

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

Profile = Literal['full','smoke']
PROFILE = cast(Profile, os.environ.get("DEEPFASHION_PROFILE", "full"))

if PROFILE not in ('full', 'smoke'):
    raise ValueError(f"DEEPFASHION_PROFILE must be 'full' or 'smoke', not {PROFILE!r}")

#----- Paths -----
#On Colab or a training machine, point these at local or Drive folders with environment variables
DATA_DIR = Path(os.environ.get("DEEPFASHION_DATA_DIR", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("DEEPFASHION_RESULTS_DIR", REPO_ROOT / ("results" if PROFILE == 'full' else "results_smoke")))

DEEP_FASHION_DIR = DATA_DIR / "DeepFashion"
HASHES_PATH = DATA_DIR / "hashes.json"

#Committed to the repository, so every machine trains on the identical split
SPLITS_DIR = REPO_ROOT / "splits"

#----- Split -----
#The split is drawn once with this seed and saved; every run loads the saved file
SPLIT_SEED = 42
SPLIT_VERSION = "v1"

TRAIN_FRACTION = .70
VAL_FRACTION = .15
TEST_FRACTION = .15

#A category is kept only if a stratified split gives it at least this many validation images
MIN_VAL_PER_CATEGORY = 100

#Guide rule of thumb: thin below 100 training examples per class, 30 or more per class in val and test
MIN_TRAIN_PER_CATEGORY = 100
MIN_EVAL_PER_CATEGORY = 30

#Caps on split sizes (None = whole split). Only the smoke profile sets them
TRAIN_LIMIT : int | None = None
EVAL_LIMIT : int | None = None

#----- Images -----
IMAGE_SIZE = 224
CROP_SCALE = (0.7, 1.0)

#Images are padded to a square before resizing, so nothing is cut off. White matches most shop-photo backgrounds
PAD_FILL = 255

#----- Data loading -----
NUM_WORKERS = 4 #DataLoader processes that decode and augment images
EVAL_BATCH_SIZE = 128
HASH_THREADS = 16 #Threads reading image files when hashing them

#----- Training defaults (R0) -----
BATCH_SIZE = 64
EPOCHS = 2.0
EVALS_PER_EPOCH = 6 #Validation-subset evaluations per epoch; the full validation set is scored once at the end
EVAL_SUBSET_SIZE = 2000

BACKBONE_LR = 1e-4 #Pretrained backbone
HEAD_LR = 1e-3 #New, randomly initialized heads
SCRATCH_LR = 1e-3 #Every parameter of a model trained from scratch (experiment 3)
WEIGHT_DECAY = 1e-4

#An attribute is predicted present when its sigmoid probability exceeds this
ATTRIBUTE_THRESHOLD = 0.5

#----- Learning-rate schedules (experiment 2) -----
STEP_DECAY_EVERY = 4000 #'step': multiply the learning rate by STEP_GAMMA every this many iterations
STEP_GAMMA = 0.1
PLATEAU_PATIENCE = 2 #'plateau': evaluations without a better validation score before decaying
PLATEAU_FACTOR = 0.1

#----- Experiments -----
SEEDS = (0, 1, 2) #Training seeds for every compared configuration (E7)
DATA_FRACTIONS = (0.1, 0.25, 0.5, 1.0) #Data-size learning curve (E6)
DATA_SIZE_SEEDS = (0,)
SCRATCH_EPOCHS = 4.0 #Experiment 3 trains longer, to find where scratch training catches up

#----- Pipeline checks -----
EXAMPLE_GRID_SIZE = 16 #E1
INITIAL_LOSS_BATCH_SIZE = 64 #E2
OVERFIT_SAMPLES = 32 #E3
OVERFIT_STEPS = 300
OVERFIT_LR = 1e-3
OVERFIT_LOG_EVERY = 50
THROUGHPUT_ITERATIONS = 30
THROUGHPUT_WARMUP = 5

#----- Evaluation -----
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 0
CI_Z = 1.96 #95% confidence intervals
MISTAKE_GALLERY_SIZE = 12

#----- Smoke profile -----
#Same code path and experiment structure, shrunk so the whole pipeline runs in minutes
if PROFILE == 'smoke':
    TRAIN_LIMIT = 640 #10 iterations per epoch at BATCH_SIZE 64
    EVAL_LIMIT = 512
    EVALS_PER_EPOCH = 2
    EVAL_SUBSET_SIZE = 128
    STEP_DECAY_EVERY = 10
    SEEDS = (0,)
    BOOTSTRAP_SAMPLES = 50
    THROUGHPUT_ITERATIONS = 3
    THROUGHPUT_WARMUP = 1
