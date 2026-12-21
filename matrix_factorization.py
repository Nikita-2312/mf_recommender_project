import numpy as np

class BiasedMatrixFactorization:
    """
    Biased matrix factorization:
      r_hat_ui = global_mean + user_bias[u] + item_bias[i] + dot(P[u], Q[i])

    SGD updates are implemented explicitly, with L2 regularization.
    """
    def __init__(self, n_factors=20, learning_rate=0.005,
                 reg=0.05, epochs=25, seed=123):
        self.n_factors = n_factors
        self.lr = learning_rate
        self.reg = reg
        self.epochs = epochs
        self.seed = seed
        self.training_rmse_history = []

    def fit(self, train_data, verbose=False):
        users = train_data["user_id"].to_numpy(dtype=int)
        items = train_data["movie_id"].to_numpy(dtype=int)
        ratings = train_data["rating"].to_numpy(dtype=float)

        self.global_mean = float(ratings.mean())
        n_users = int(users.max()) + 1
        n_items = int(items.max()) + 1
        rng = np.random.default_rng(self.seed)

        self.user_factors = rng.normal(0, 0.1, (n_users, self.n_factors))
        self.item_factors = rng.normal(0, 0.1, (n_items, self.n_factors))
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)

        for epoch in range(self.epochs):
            squared_error = 0.0

            for idx in rng.permutation(len(ratings)):
                u, i, actual = users[idx], items[idx], ratings[idx]
                pu = self.user_factors[u].copy()
                qi = self.item_factors[i].copy()

                prediction = (
                    self.global_mean + self.user_bias[u] + self.item_bias[i]
                    + np.dot(pu, qi)
                )
                error = actual - prediction
                squared_error += error ** 2

                self.user_bias[u] += self.lr * (
                    error - self.reg * self.user_bias[u]
                )
                self.item_bias[i] += self.lr * (
                    error - self.reg * self.item_bias[i]
                )

                self.user_factors[u] += self.lr * (
                    error * qi - self.reg * pu
                )
                self.item_factors[i] += self.lr * (
                    error * pu - self.reg * qi
                )

            epoch_rmse = float(np.sqrt(squared_error / len(ratings)))
            self.training_rmse_history.append(epoch_rmse)
            if verbose and (epoch == 0 or (epoch + 1) % 5 == 0):
                print(f"Epoch {epoch + 1}/{self.epochs}: training RMSE={epoch_rmse:.4f}")

        return self

    def predict(self, test_data):
        predictions = []
        for u, i in zip(test_data["user_id"], test_data["movie_id"]):
            u, i = int(u), int(i)
            if u < len(self.user_bias) and i < len(self.item_bias):
                value = (
                    self.global_mean + self.user_bias[u] + self.item_bias[i]
                    + np.dot(self.user_factors[u], self.item_factors[i])
                )
            else:
                value = self.global_mean
            predictions.append(value)
        return np.asarray(predictions, dtype=float)
