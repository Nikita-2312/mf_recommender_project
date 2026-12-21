import numpy as np
from config import TEST_SIZE, VALIDATION_SIZE

def train_test_split(data, seed, test_size=TEST_SIZE):
    """Random interaction split. The seed makes the split reproducible."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data))
    n_test = int(round(len(data) * test_size))
    test_idx = order[:n_test]
    train_idx = order[n_test:]
    return (
        data.iloc[train_idx].reset_index(drop=True),
        data.iloc[test_idx].reset_index(drop=True)
    )

def train_validation_split(train_data, seed, validation_size=VALIDATION_SIZE):
    """Create validation data only from the outer training data."""
    return train_test_split(train_data, seed + 1000, validation_size)
