"""Learn to read handwritten digits, then draw one it got wrong: python examples/digits.py"""
from pathlib import Path

import numpy as np

from nnet import Network

data = np.loadtxt(Path(__file__).parent.parent / "data/digits.csv.gz", delimiter=",")
x, y = data[:, :64] / 16, data[:, 64].astype(int)
order = np.random.default_rng(1).permutation(len(x))
train, test = order[:1437], order[1437:]


def show(entry):
    if entry["epoch"] in (1, 2, 5, 10, 20, 40):
        print(f"epoch {entry['epoch']:>2}   loss {entry['loss']:.3f}")


net = Network([64, 48, 10])
print(f"{sum(p.size for p, _ in net.parameters()):,} weights, {len(train):,} digits to learn from\n")
net.fit(x[train], y[train], epochs=40, rate=0.005, decay=0.01, log=show)
print(f"\nOn {len(test)} digits it had never seen: {net.accuracy(x[test], y[test]):.1%} right")

wrong = test[net.predict(x[test]) != y[test]]
if len(wrong):
    i = wrong[0]
    guess, sure = net.predict(x[[i]])[0], net.probabilities(x[[i]]).max()
    print(f"\nOne it got wrong. It said {guess} ({sure:.0%} sure), the label says {y[i]}:\n")
    for row in x[i].reshape(8, 8):
        print("   " + "".join(" .:-=+*#%@"[int(v * 9)] * 2 for v in row))
