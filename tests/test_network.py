from pathlib import Path

import numpy as np
import pytest

from nnet import Network, Relu, Tanh
from nnet.network import cross_entropy, softmax


@pytest.mark.parametrize("activation", [Relu, Tanh])
def test_gradients_match_nudging_each_weight(activation):
    """The test that matters. Move one weight a tiny bit, see how the loss really
    changes, and compare with what backpropagation said."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(6, 5)), rng.integers(0, 3, 6)
    net = Network([5, 7, 4, 3], activation)
    _, grad = cross_entropy(net.forward(x), y)
    input_grad = net.backward(grad)
    h = 1e-6

    def slope(array, i):
        old = array[i]
        array[i] = old + h; up = cross_entropy(net.forward(x), y)[0]
        array[i] = old - h; down = cross_entropy(net.forward(x), y)[0]
        array[i] = old
        return (up - down) / (2 * h)

    for p, g in net.parameters():
        g = g.copy()
        for i in np.ndindex(p.shape):
            assert g[i] == pytest.approx(slope(p, i), abs=1e-6)
    for i in np.ndindex(x.shape):
        assert input_grad[i] == pytest.approx(slope(x, i), abs=1e-6)


def test_softmax_survives_huge_scores():
    p = softmax(np.array([[1000.0, 1000.0, -1000.0]]))
    assert p.tolist() == [[0.5, 0.5, 0.0]]


def test_untrained_loss_is_what_guessing_costs():
    loss, _ = cross_entropy(np.zeros((4, 10)), np.array([0, 3, 5, 9]))
    assert loss == pytest.approx(np.log(10))


def test_learns_xor():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0])
    net = Network([2, 8, 2], Tanh)
    net.fit(x, y, epochs=400, batch=4, rate=0.02)
    assert net.accuracy(x, y) == 1


def test_one_layer_cannot_learn_xor():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0])
    net = Network([2, 2])
    net.fit(x, y, epochs=800, batch=4, rate=0.02)
    assert net.accuracy(x, y) < 1


def test_reads_digits_it_has_not_seen():
    data = np.loadtxt(Path(__file__).parent.parent / "data/digits.csv.gz", delimiter=",")
    x, y = data[:, :64] / 16, data[:, 64].astype(int)
    order = np.random.default_rng(0).permutation(len(x))
    net = Network([64, 48, 10])
    history = net.fit(x[order[:1400]], y[order[:1400]], epochs=25, rate=0.005, decay=0.01)
    assert history[-1]["loss"] < history[0]["loss"] / 10
    assert net.accuracy(x[order[1400:]], y[order[1400:]]) > 0.95


def test_same_seed_same_network():
    a, b = Network([3, 4, 2], seed=5), Network([3, 4, 2], seed=5)
    assert all((p == q).all() for (p, _), (q, _) in zip(a.parameters(), b.parameters()))


def test_mismatched_data():
    with pytest.raises(ValueError):
        Network([2, 2]).fit(np.zeros((3, 2)), np.zeros(2, int))
