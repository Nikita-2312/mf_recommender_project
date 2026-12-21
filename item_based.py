import numpy as np

class ItemBasedCF:
    """
    Item-item cosine similarity based on the training user-item matrix.
    Predicts a rating using the top-k similar items rated by that user.
    """
    def __init__(self, k=20):
        self.k = k

    def fit(self, train_data):
        self.global_mean = float(train_data["rating"].mean())
        self.item_means = train_data.groupby("movie_id")["rating"].mean().to_dict()

        n_users = int(train_data["user_id"].max()) + 1
        n_items = int(train_data["movie_id"].max()) + 1
        matrix = np.zeros((n_users, n_items), dtype=np.float32)
        matrix[
            train_data["user_id"].to_numpy(dtype=int),
            train_data["movie_id"].to_numpy(dtype=int)
        ] = train_data["rating"].to_numpy(dtype=np.float32)

        norms = np.linalg.norm(matrix, axis=0)
        norms[norms == 0] = 1e-12
        self.similarity = (matrix.T @ matrix) / np.outer(norms, norms)
        np.fill_diagonal(self.similarity, 0.0)

        self.user_ratings = {}
        for user_id, group in train_data.groupby("user_id"):
            self.user_ratings[int(user_id)] = (
                group["movie_id"].to_numpy(dtype=int),
                group["rating"].to_numpy(dtype=float)
            )
        return self

    def predict(self, test_data):
        output = []
        for user_id, movie_id in zip(test_data["user_id"], test_data["movie_id"]):
            user_id, movie_id = int(user_id), int(movie_id)
            fallback = self.item_means.get(movie_id, self.global_mean)

            if user_id not in self.user_ratings or movie_id >= self.similarity.shape[0]:
                output.append(fallback)
                continue

            rated_items, ratings = self.user_ratings[user_id]
            similarities = self.similarity[movie_id, rated_items]
            top = np.argsort(-np.abs(similarities))[:self.k]
            selected_sim = similarities[top]
            selected_ratings = ratings[top]
            denominator = np.sum(np.abs(selected_sim))

            if denominator < 1e-12:
                output.append(fallback)
            else:
                output.append(np.sum(selected_sim * selected_ratings) / denominator)

        return np.asarray(output, dtype=float)
