"""Stack layers, measure the error, learn."""
from __future__ import annotations

import numpy as np

from .layers import Dense, Relu


def softmax(z: np.ndarray) -> np.ndarray:
    """Scores to probabilities. Subtracting the largest first stops exp() overflowing."""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(z: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """How surprised we were by the right answers, and the gradient for the scores.

    Softmax and this loss together have a lovely derivative: prediction minus truth.
    """
    n = len(y)
    p = softmax(z)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    grad = p.copy()
    grad[np.arange(n), y] -= 1
    return float(loss), grad / n


class Adam:
    """Gradient descent with two improvements: momentum, so it doesn't zigzag, and a
    separate step size for every weight."""

    def __init__(self, params, rate=0.01, decay=0.0):
        self.params, self.rate, self.decay, self.t = params, rate, decay, 0
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]

    def step(self):
        self.t += 1
        for (p, g), m, v in zip(self.params, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            # Both averages start at zero, so early on they read too low. Correct for it.
            step = (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)
            p -= self.rate * (step + (self.decay * p if p.ndim > 1 else 0))


class Network:
    def __init__(self, sizes: list[int], activation=Relu, seed: int = 0):
        """Network([64, 32, 10]) takes 64 numbers, has one hidden layer of 32, and picks from 10."""
        self.rng = np.random.default_rng(seed)
        self.layers = []
        for a, b in zip(sizes, sizes[1:]):
            self.layers += [Dense(a, b, self.rng), activation()]
        self.layers.pop()  # no bend after the last layer

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def fit(self, x, y, epochs=50, batch=32, rate=0.01, decay=0.0, validation=None, log=None) -> list[dict]:
        if len(x) != len(y):
            raise ValueError("x and y must be the same length")
        optimiser, history = Adam(self.parameters(), rate, decay), []
        for epoch in range(1, epochs + 1):
            total = 0.0
            for rows in np.array_split(self.rng.permutation(len(x)), max(1, len(x) // batch)):
                loss, grad = cross_entropy(self.forward(x[rows]), y[rows])
                self.backward(grad)
                optimiser.step()
                total += loss * len(rows)
            entry = {"epoch": epoch, "loss": total / len(x)}
            if validation:
                entry["accuracy"] = self.accuracy(*validation)
            history.append(entry)
            if log:
                log(entry)
        return history

    def probabilities(self, x) -> np.ndarray:
        return softmax(self.forward(x))

    def predict(self, x) -> np.ndarray:
        return self.forward(x).argmax(axis=1)

    def accuracy(self, x, y) -> float:
        return float((self.predict(x) == y).mean())
