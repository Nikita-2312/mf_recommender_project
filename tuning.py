import pandas as pd
from config import (
    FACTORS_TO_TEST, REGULARIZATIONS_TO_TEST,
    LEARNING_RATE, EPOCHS
)
from data_split import train_validation_split
from matrix_factorization import BiasedMatrixFactorization
from metrics import rmse

def tune_matrix_factorization(train_data, seed):
    """
    Select factors and regularization using validation data only.
    The outer test split must not be passed to this function.
    """
    fit_data, validation_data = train_validation_split(train_data, seed)
    rows = []
    best_config = None
    best_score = float("inf")

    for factors in FACTORS_TO_TEST:
        for reg in REGULARIZATIONS_TO_TEST:
            print(f"  Validation: factors={factors}, reg={reg}")
            model = BiasedMatrixFactorization(
                n_factors=factors,
                learning_rate=LEARNING_RATE,
                reg=reg,
                epochs=EPOCHS,
                seed=seed
            ).fit(fit_data)

            predictions = model.predict(validation_data).clip(1, 5)
            score = rmse(validation_data["rating"], predictions)
            rows.append({
                "factors": factors,
                "regularization": reg,
                "validation_RMSE": score
            })

            if score < best_score:
                best_score = score
                best_config = {"n_factors": factors, "reg": reg}

    return best_config, pd.DataFrame(rows)
