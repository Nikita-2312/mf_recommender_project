import numpy as np
from config import TOP_N, RELEVANT_RATING

def mae(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs(actual - predicted)))

def rmse(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))

def ndcg_at_k(test_data, predictions, k=TOP_N, relevant_rating=RELEVANT_RATING):
    """
    NDCG@K on each user's held-out test interactions.
    Ratings >= relevant_rating are considered relevant.
    This is a held-out-interaction ranking evaluation, not full-catalogue ranking.
    """
    frame = test_data[["user_id", "rating"]].copy()
    frame["prediction"] = np.asarray(predictions, dtype=float)
    user_scores = []

    for _, group in frame.groupby("user_id"):
        relevance = (group["rating"].to_numpy() >= relevant_rating).astype(float)
        scores = group["prediction"].to_numpy()
        order = np.argsort(-scores)[:k]
        ideal_order = np.argsort(-relevance)[:k]

        discounts = 1.0 / np.log2(np.arange(2, len(order) + 2))
        ideal_discounts = 1.0 / np.log2(np.arange(2, len(ideal_order) + 2))
        dcg = np.sum(relevance[order] * discounts)
        idcg = np.sum(relevance[ideal_order] * ideal_discounts)

        if idcg > 0:
            user_scores.append(dcg / idcg)

    return float(np.mean(user_scores)) if user_scores else 0.0

def evaluate_model(test_data, predictions, model_name):
    predictions = np.clip(np.asarray(predictions, dtype=float), 1.0, 5.0)
    actual = test_data["rating"].to_numpy(dtype=float)
    return {
        "model": model_name,
        "MAE": mae(actual, predictions),
        "RMSE": rmse(actual, predictions),
        "NDCG@10": ndcg_at_k(test_data, predictions)
    }
