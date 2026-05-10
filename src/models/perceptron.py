import numpy as np


def _add_bias(X):
    return np.c_[np.ones((X.shape[0], 1)), X]


class Perceptron:
    def __init__(self, lr=0.01, epochs=100, seed=42):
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
        if self.is_binary:
            target = np.where(y.ravel() >= 0, 1, -1).astype(float)
            self.W = rng.normal(0.0, 0.01, size=Xb.shape[1])
            for _ in range(self.epochs):
                scores = Xb @ self.W
                pred = np.where(scores >= 0, 1.0, -1.0)
                mask = pred != target
                errors = int(np.sum(mask))
                if errors:
                    self.W += self.lr * (Xb[mask].T @ (target[mask] - pred[mask])) / Xb.shape[0]
                self.learning_curve.append(errors / Xb.shape[0])
                if errors == 0:
                    break
        else:
            target = y.astype(float)
            self.W = rng.normal(0.0, 0.01, size=(Xb.shape[1], target.shape[1]))
            for _ in range(self.epochs):
                scores = Xb @ self.W
                pred_idx = np.argmax(scores, axis=1)
                true_idx = np.argmax(target, axis=1)
                pred_vec = -np.ones_like(target)
                pred_vec[np.arange(Xb.shape[0]), pred_idx] = 1.0
                mask = pred_idx != true_idx
                errors = int(np.sum(mask))
                if errors:
                    self.W += self.lr * (Xb[mask].T @ (target[mask] - pred_vec[mask])) / Xb.shape[0]
                self.learning_curve.append(errors / Xb.shape[0])
                if errors == 0:
                    break
        return self

    def decision_function(self, X):
        return _add_bias(np.asarray(X, dtype=float)) @ self.W

    def predict(self, X):
        scores = self.decision_function(X)
        if self.is_binary:
            return np.where(scores >= 0, 1, -1).astype(int)
        return np.argmax(scores, axis=1).astype(int)

    def get_learning_curve(self):
        return list(self.learning_curve)
