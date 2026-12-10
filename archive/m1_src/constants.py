from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

DEEP_FASHION_DIR = DATA_DIR / "DeepFashion"

BATCH_SIZE = 128

NUM_CATEGORIES = 50
NUM_ATTRIBUTES = 1000

RANDOM_SEED = 42

MIN_CATEGORY_RATE = .01
MIN_ATTRIBUTE_RATE = .01