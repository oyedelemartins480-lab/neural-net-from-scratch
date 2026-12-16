"""Separate two spirals no straight line can: python examples/spirals.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from nnet import Network, Tanh

rng = np.random.default_rng(3)
n = 220
t = np.sqrt(rng.uniform(0.02, 1, n)) * 3.2 * np.pi
arm = np.c_[t * np.cos(t), t * np.sin(t)] / (3.2 * np.pi)
x = np.r_[arm, -arm] + rng.normal(0, 0.018, (2 * n, 2))
y = np.repeat([0, 1], n)

grid = np.linspace(-1.2, 1.2, 300)
points = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
net = Network([2, 32, 32, 2], activation=Tanh, seed=2)
colours = LinearSegmentedColormap.from_list("two", ["#f6b99b", "#fbf7f0", "#9cc4dd"])
fig, axes = plt.subplots(1, 4, figsize=(14, 4.1), facecolor="#fbf7f0")
done = 0
for ax, epochs in zip(axes, (1, 20, 80, 300)):
    net.fit(x, y, epochs=epochs - done, rate=0.01)
    done = epochs
    ax.imshow(net.probabilities(points)[:, 1].reshape(300, 300), extent=(-1.2, 1.2, -1.2, 1.2), origin="lower", cmap=colours, vmin=0, vmax=1)
    ax.scatter(*x.T, c=np.where(y == 0, "#c4441c", "#1c5d86"), s=9, linewidths=0)
    ax.set_title(f"{epochs} pass{'es' * (epochs > 1)}: {net.accuracy(x, y):.0%}", fontsize=14, color="#2a241d", loc="left", pad=8)
    ax.set_axis_off()
fig.tight_layout()
out = Path(__file__).parent.parent / "assets/spirals.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=120)
