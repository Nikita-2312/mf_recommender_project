import matplotlib.pyplot as plt
from config import RESULTS_DIR

def save_result_graphs(results, tuning_frames=None, training_history=None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    mean_scores = results.groupby("model")[["MAE", "RMSE"]].mean()
    ax = mean_scores.plot(kind="bar", figsize=(11, 6))
    ax.set_title("Recommendation Model Comparison")
    ax.set_ylabel("Error (lower is better)")
    ax.set_xlabel("Model")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=300)
    plt.close()

    ndcg = results.groupby("model")["NDCG@10"].mean()
    ax = ndcg.plot(kind="bar", figsize=(10, 5))
    ax.set_title("Ranking Performance: NDCG@10")
    ax.set_ylabel("NDCG@10 (higher is better)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "ndcg_comparison.png", dpi=300)
    plt.close()

    if tuning_frames:
        tuning = __import__("pandas").concat(tuning_frames, ignore_index=True)
        pivot = tuning.pivot_table(
            index="factors", columns="regularization",
            values="validation_RMSE", aggfunc="mean"
        )
        ax = pivot.plot(marker="o", figsize=(9, 5))
        ax.set_title("Latent Factors and Regularization vs Validation RMSE")
        ax.set_xlabel("Number of latent factors")
        ax.set_ylabel("Validation RMSE (lower is better)")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "hyperparameter_comparison.png", dpi=300)
        plt.close()

    if training_history:
        ax = plt.figure(figsize=(8, 5)).gca()
        for label, history in training_history.items():
            ax.plot(range(1, len(history) + 1), history, label=label)
        ax.set_title("Training RMSE Across Epochs")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training RMSE")
        ax.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "training_loss.png", dpi=300)
        plt.close()
