import pandas as pd
from config import (
    SPLIT_SEEDS, LEARNING_RATE, EPOCHS, RESULTS_DIR
)
from data_split import train_test_split
from baselines import GlobalMean, ItemMean, BiasOnly
from item_based import ItemBasedCF
from matrix_factorization import BiasedMatrixFactorization
from tuning import tune_matrix_factorization
from metrics import evaluate_model
from visualization import save_result_graphs

def run_experiments(data, run_tuning=True):
    all_rows = []
    tuning_frames = []
    training_history = {}

    for split_no, seed in enumerate(SPLIT_SEEDS, start=1):
        print(f"\\n========== Split {split_no}, seed={seed} ==========")
        train_data, test_data = train_test_split(data, seed)

        model_predictions = []

        global_model = GlobalMean().fit(train_data)
        model_predictions.append(("Global Mean", global_model.predict(test_data)))

        item_mean_model = ItemMean().fit(train_data)
        model_predictions.append(("Item Mean", item_mean_model.predict(test_data)))

        bias_model = BiasOnly(
            learning_rate=LEARNING_RATE, reg=0.02,
            epochs=EPOCHS, seed=seed
        ).fit(train_data)
        model_predictions.append(("Bias Only", bias_model.predict(test_data)))

        print("Fitting item-based collaborative filtering...")
        item_model = ItemBasedCF(k=20).fit(train_data)
        model_predictions.append(("Item-Based CF", item_model.predict(test_data)))

        if run_tuning:
            best_config, tuning_df = tune_matrix_factorization(train_data, seed)
            tuning_df["split_seed"] = seed
            tuning_frames.append(tuning_df)
        else:
            best_config = {"n_factors": 20, "reg": 0.05}

        print("Selected matrix factorization parameters:", best_config)
        mf_model = BiasedMatrixFactorization(
            n_factors=best_config["n_factors"],
            learning_rate=LEARNING_RATE,
            reg=best_config["reg"],
            epochs=EPOCHS,
            seed=seed
        ).fit(train_data, verbose=True)

        model_predictions.append((
            "Biased Matrix Factorization",
            mf_model.predict(test_data)
        ))
        training_history[f"split_{seed}"] = mf_model.training_rmse_history

        for name, predictions in model_predictions:
            row = evaluate_model(test_data, predictions, name)
            row["split_seed"] = seed
            row["factors"] = best_config["n_factors"] if name == "Biased Matrix Factorization" else None
            row["regularization"] = best_config["reg"] if name == "Biased Matrix Factorization" else None
            all_rows.append(row)
            print(
                f"{name}: MAE={row['MAE']:.4f}, "
                f"RMSE={row['RMSE']:.4f}, NDCG@10={row['NDCG@10']:.4f}"
            )

    results = pd.DataFrame(all_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / "results_by_split.csv", index=False)

    summary = results.groupby("model")[["MAE", "RMSE", "NDCG@10"]].agg(["mean", "std"])
    summary.to_csv(RESULTS_DIR / "summary_mean_std.csv")

    if tuning_frames:
        pd.concat(tuning_frames, ignore_index=True).to_csv(
            RESULTS_DIR / "hyperparameter_tuning.csv", index=False
        )

    save_result_graphs(results, tuning_frames, training_history)
    print("\\n========== Mean and standard deviation across splits ==========")
    print(summary.round(4))
    print(f"\\nResults saved in: {RESULTS_DIR}")
    return results, summary
