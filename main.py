from data_loader import load_movielens
from experiment import run_experiments

def main():
    data = load_movielens()
    print("MovieLens 100K loaded.")
    print("Ratings:", len(data))
    print("Users:", data["user_id"].nunique())
    print("Movies:", data["movie_id"].nunique())
    print("Rating range:", data["rating"].min(), "-", data["rating"].max())

    run_experiments(data, run_tuning=True)

if __name__ == "__main__":
    main()
