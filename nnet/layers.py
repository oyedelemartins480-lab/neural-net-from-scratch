"""
Every layer knows two things:

  forward    given my input, here is my output
  backward   given how the error changes with my output, here is how it changes
             with my input (and I'll note how it changes with my weights)

Chain the first left to right and you have a prediction. Chain the second right to
left and you have learning. That second chain is backpropagation.
"""
from __future__ import annotations

import numpy as np


class Dense:
    """output = input @ W + b"""

    def __init__(self, inputs: int, outputs: int, rng: np.random.Generator):
        # He initialisation. Too big and the numbers explode through the layers, too
        # small and they fade to nothing. This keeps their spread about the same.
        self.W = rng.normal(0, np.sqrt(2 / inputs), (inputs, outputs))
        self.b = np.zeros(outputs)
        self.dW, self.db = np.zeros_like(self.W), np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad: np.ndarray) -> np.ndarray:
        self.dW[...] = self.x.T @ grad    # weight i->j is to blame by (input i) x (error at j)
        self.db[...] = grad.sum(axis=0)
        return grad @ self.W.T

    def parameters(self):
        return [(self.W, self.dW), (self.b, self.db)]


class Relu:
    """Keep what's positive. Without a bend like this between them, any stack of Dense
    layers collapses into a single one, and could only ever draw straight lines."""

    def forward(self, x):
        self.on = x > 0
        return x * self.on

    def backward(self, grad):
        return grad * self.on

    def parameters(self):
        return []


class Tanh:
    """A smooth bend between -1 and 1."""

    def forward(self, x):
        self.y = np.tanh(x)
        return self.y

    def backward(self, grad):
        return grad * (1 - self.y**2)

    def parameters(self):
        return []
