import numpy as np


class MLP:
    def __init__(self, hidden_layers=None, lr=0.01, epochs=200, seed=42, grad_clip=5.0):
        self.hidden_layers = list(hidden_layers or [16])
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.grad_clip = grad_clip
        self.weights = []
        self.biases = []
        self.learning_curve = []
        self.is_binary = True

    @staticmethod
    def _tanh_deriv(a):
        return 1.0 - a ** 2

    def _forward(self, X):
        activations = [X]
        z_values = []
        a = X
        for W, b in zip(self.weights, self.biases):
            z = a @ W + b
            a = np.tanh(z)
            z_values.append(z)
            activations.append(a)
        return activations, z_values

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.is_binary = (y.ndim == 1)
        Y = np.where(y.ravel() >= 0, 1, -1).astype(float).reshape(-1, 1) if self.is_binary else y.astype(float)
        layer_sizes = [X.shape[1]] + self.hidden_layers + [Y.shape[1]]
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(rng.uniform(-limit, limit, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out)))
        n = X.shape[0]
        for _ in range(self.epochs):
            activations, _ = self._forward(X)
            err = activations[-1] - Y
            mse = float(np.mean(err ** 2))
            self.learning_curve.append(mse)
            delta = (2.0 / n) * err * self._tanh_deriv(activations[-1])
            for layer in range(len(self.weights) - 1, -1, -1):
                grad_W = activations[layer].T @ delta
                grad_b = np.sum(delta, axis=0, keepdims=True)
                grad_W = np.clip(grad_W, -self.grad_clip, self.grad_clip)
                grad_b = np.clip(grad_b, -self.grad_clip, self.grad_clip)
                if layer > 0:
                    delta = (delta @ self.weights[layer].T) * self._tanh_deriv(activations[layer])
                self.weights[layer] -= self.lr * grad_W
                self.biases[layer] -= self.lr * grad_b
            if not np.isfinite(mse):
                self.lr *= 0.1
        return self

    def decision_function(self, X):
        activations, _ = self._forward(np.asarray(X, dtype=float))
        out = activations[-1]
        return out.ravel() if self.is_binary else out

    def predict(self, X):
        out = self.decision_function(X)
        if self.is_binary:
            return np.where(out >= 0, 1, -1).astype(int)
        return np.argmax(out, axis=1).astype(int)

    def get_learning_curve(self):
        return list(self.learning_curve)
