import numpy as np

class GlobalMean:
    def fit(self, train_data):
        self.mean = float(train_data["rating"].mean())
        return self

    def predict(self, test_data):
        return np.full(len(test_data), self.mean, dtype=float)

class ItemMean:
    def fit(self, train_data):
        self.global_mean = float(train_data["rating"].mean())
        self.item_means = train_data.groupby("movie_id")["rating"].mean().to_dict()
        return self

    def predict(self, test_data):
        return np.array([
            self.item_means.get(int(movie_id), self.global_mean)
            for movie_id in test_data["movie_id"]
        ], dtype=float)

class BiasOnly:
    """
    Bias model:
      prediction = global_mean + user_bias + item_bias
    Bias parameters are optimized with SGD and L2 regularization.
    """
    def __init__(self, learning_rate=0.005, reg=0.02, epochs=25, seed=123):
        self.lr = learning_rate
        self.reg = reg
        self.epochs = epochs
        self.seed = seed

    def fit(self, train_data):
        users = train_data["user_id"].to_numpy(dtype=int)
        items = train_data["movie_id"].to_numpy(dtype=int)
        ratings = train_data["rating"].to_numpy(dtype=float)

        self.global_mean = float(ratings.mean())
        self.user_bias = np.zeros(users.max() + 1)
        self.item_bias = np.zeros(items.max() + 1)
        rng = np.random.default_rng(self.seed)

        for _ in range(self.epochs):
            for idx in rng.permutation(len(ratings)):
                u, i, actual = users[idx], items[idx], ratings[idx]
                prediction = self.global_mean + self.user_bias[u] + self.item_bias[i]
                error = actual - prediction

                old_user_bias = self.user_bias[u]
                old_item_bias = self.item_bias[i]
                self.user_bias[u] += self.lr * (error - self.reg * old_user_bias)
                self.item_bias[i] += self.lr * (error - self.reg * old_item_bias)
        return self

    def predict(self, test_data):
        predictions = []
        for u, i in zip(test_data["user_id"], test_data["movie_id"]):
            ub = self.user_bias[int(u)] if int(u) < len(self.user_bias) else 0.0
            ib = self.item_bias[int(i)] if int(i) < len(self.item_bias) else 0.0
            predictions.append(self.global_mean + ub + ib)
        return np.asarray(predictions)
