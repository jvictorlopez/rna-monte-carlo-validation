import numpy as np


def _add_bias(X):
    return np.c_[np.ones((X.shape[0], 1)), X]


class Adaline:
    def __init__(self, lr=0.001, epochs=100, seed=42):
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.W = None
        self.learning_curve = []
        self.is_binary = True

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        Xb = _add_bias(np.asarray(X, dtype=float))
        y = np.asarray(y)
        self.is_binary = (y.ndim == 1)
        target = np.where(y.ravel() >= 0, 1, -1).astype(float).reshape(-1, 1) if self.is_binary else y.astype(float)
        self.W = rng.normal(0.0, 0.01, size=(Xb.shape[1], target.shape[1]))
        for _ in range(self.epochs):
            out = Xb @ self.W
            err = target - out
            self.W += self.lr * (Xb.T @ err) / Xb.shape[0]
            mse = float(np.mean(err ** 2))
            self.learning_curve.append(mse)
            if not np.isfinite(mse):
                self.lr *= 0.1
                self.W = np.nan_to_num(self.W, nan=0.0, posinf=0.0, neginf=0.0)
        return self

    def decision_function(self, X):
        scores = _add_bias(np.asarray(X, dtype=float)) @ self.W
        return scores.ravel() if self.is_binary else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if self.is_binary:
            return np.where(scores >= 0, 1, -1).astype(int)
        return np.argmax(scores, axis=1).astype(int)

    def get_learning_curve(self):
        return list(self.learning_curve)
