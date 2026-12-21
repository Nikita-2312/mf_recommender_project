from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "dataset" / "ml-100k" / "u.data"
RESULTS_DIR = PROJECT_DIR / "results"

# Reproducible evaluation
SPLIT_SEEDS = [42, 52, 62]
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.10

# Matrix factorization settings
FACTORS_TO_TEST = [10, 20, 30, 50]
REGULARIZATIONS_TO_TEST = [0.01, 0.05, 0.10]
LEARNING_RATE = 0.005
EPOCHS = 25

# Ranking metric settings
TOP_N = 10
RELEVANT_RATING = 4.0
