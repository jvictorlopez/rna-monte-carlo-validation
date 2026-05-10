import numpy as np


class RBFNetwork:
    def __init__(self, k=30, kmeans_iters=50, seed=42):
        self.k = k
        self.kmeans_iters = kmeans_iters
        self.seed = seed
        self.centers = None
        self.sigma = None
        self.W = None
        self.learning_curve = []
        self.is_binary = True

    def _kmeans(self, X):
        rng = np.random.default_rng(self.seed)
        k = min(self.k, X.shape[0])
        centers = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
        for _ in range(self.kmeans_iters):
            d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(d2, axis=1)
            new_centers = centers.copy()
            for j in range(k):
                mask = labels == j
                if np.any(mask):
                    new_centers[j] = X[mask].mean(axis=0)
                else:
                    new_centers[j] = X[rng.integers(0, X.shape[0])]
            shift = np.linalg.norm(new_centers - centers)
            centers = new_centers
            if shift < 1e-6:
                break
        return centers

    def _compute_sigma(self):
        if self.centers.shape[0] <= 1:
            return 1.0
        d = np.sqrt(np.sum((self.centers[:, None, :] - self.centers[None, :, :]) ** 2, axis=2))
        vals = d[d > 0]
        return float(np.mean(vals)) if vals.size else 1.0

    def _phi(self, X):
        d2 = np.sum((X[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        sigma2 = max(self.sigma ** 2, 1e-8)
        return np.exp(-d2 / (2.0 * sigma2))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.is_binary = (y.ndim == 1)
        Y = np.where(y.ravel() >= 0, 1, -1).astype(float).reshape(-1, 1) if self.is_binary else y.astype(float)
        self.centers = self._kmeans(X)
        self.sigma = self._compute_sigma()
        Phi = self._phi(X)
        Phib = np.c_[np.ones((Phi.shape[0], 1)), Phi]
        self.W = np.linalg.pinv(Phib) @ Y
        pred = Phib @ self.W
        self.learning_curve = [float(np.mean((Y - pred) ** 2))]
        return self

    def decision_function(self, X):
        Phi = self._phi(np.asarray(X, dtype=float))
        scores = np.c_[np.ones((Phi.shape[0], 1)), Phi] @ self.W
        return scores.ravel() if self.is_binary else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if self.is_binary:
            return np.where(scores >= 0, 1, -1).astype(int)
        return np.argmax(scores, axis=1).astype(int)

    def get_learning_curve(self):
        return list(self.learning_curve)
