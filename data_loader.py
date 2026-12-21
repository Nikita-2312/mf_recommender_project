import pandas as pd
from config import DATA_PATH

def load_movielens(path=DATA_PATH):
    """Load MovieLens 100K ratings from the tab-separated u.data file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download MovieLens 100K, extract it, and place u.data in "
            "dataset/ml-100k/."
        )

    data = pd.read_csv(
        path,
        sep="\\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python"
    )
    data = data[["user_id", "movie_id", "rating"]].copy()
    data["user_id"] = data["user_id"].astype(int)
    data["movie_id"] = data["movie_id"].astype(int)
    data["rating"] = data["rating"].astype(float)
    return data
