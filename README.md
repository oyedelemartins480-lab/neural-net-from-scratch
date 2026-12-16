<p align="center"><img src="assets/banner.svg" alt="neural-net-from-scratch" width="100%"></p>

[![CI](https://github.com/oyedelemartins480-lab/neural-net-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/oyedelemartins480-lab/neural-net-from-scratch/actions/workflows/ci.yml) ![Python 3.10+](https://img.shields.io/badge/Python%203.10%2B-f472b6?style=flat&labelColor=0e131b) ![NumPy only](https://img.shields.io/badge/NumPy%20only-f472b6?style=flat&labelColor=0e131b) ![gradient checked](https://img.shields.io/badge/gradient%20checked-f472b6?style=flat&labelColor=0e131b) [![MIT](https://img.shields.io/badge/licence-MIT-8b98a9?style=flat)](LICENSE)

PyTorch will train a network in five lines, and you'll have no idea what happened. This is the same thing written out: matrix multiplication, one rule from calculus, and NumPy.

<p align="center"><img src="assets/spirals.png" alt="Four panels of two tangled spirals. The network's regions start almost straight and bend to follow both arms as training goes on." width="100%"></p>

The background is what the network believes. It starts with a nearly straight line and learns to follow both arms.

Give it 1,437 handwritten digits and it learns to read:

```console
$ python examples/digits.py
3,610 weights, 1,437 digits to learn from

epoch  1   loss 1.373
epoch  2   loss 0.440
epoch  5   loss 0.150
epoch 10   loss 0.077
epoch 20   loss 0.031
epoch 40   loss 0.007

On 360 digits it had never seen: 98.3% right

One it got wrong. It said 7 (59% sure), the label says 4:

         ##====    
       ++##==@@    
     ..@@::++**    
     --%%--##@@##  
     ..@@@@%%++..  
       ..**++      
         **::      
         **
```

## How it learns

Three steps, over and over:

1. **Guess.** Push the numbers through the layers.
2. **Measure.** How surprised was it by the right answer? That's the loss.
3. **Blame.** Work backwards: how much did each weight add to the mistake? Move each one a little the other way.

Step 3 is **backpropagation**, and it's shorter than its reputation. For a whole layer:

```python
def forward(self, x):
    self.x = x
    return x @ self.W + self.b

def backward(self, grad):
    self.dW = self.x.T @ grad        # blame for the weights
    self.db = grad.sum(axis=0)       # blame for the biases
    return grad @ self.W.T           # pass the rest of the blame back
```

## Read the code in this order

| File | Lines of interest |
| --- | --- |
| [`layers.py`](nnet/layers.py) | `Dense`, then `Relu` and why a network needs a bend |
| [`network.py`](nnet/network.py) | Softmax, the loss, the Adam optimiser, the training loop |
| [`test_network.py`](tests/test_network.py) | How to know your backpropagation is right |

## How do you know it's correct?

A network with a wrong gradient often still learns, just badly, and you can lose days to it. So the first test nudges **every weight** by a millionth, measures how the loss really changes, and compares that with what backpropagation claimed. They have to agree.

Another test shows that a single layer *can't* learn XOR, while two can. That's why hidden layers exist.

## Use it

```bash
git clone https://github.com/oyedelemartins480-lab/neural-net-from-scratch && cd neural-net-from-scratch
pip install -e . matplotlib
python examples/digits.py
python examples/spirals.py
```

```python
from nnet import Network

net = Network([64, 48, 10])            # 64 inputs, 48 hidden, 10 choices
net.fit(x, y, epochs=40, rate=0.005)
net.predict(new_x)
```

## Try changing

- Remove the activation in `Network.__init__`. The spirals never separate.
- Set `rate=1`. Watch the loss jump about.
- Use `[64, 4, 10]`. How few hidden units can still read digits?

**Not here:** convolutions, GPUs, automatic differentiation. After this, PyTorch's `loss.backward()` should stop looking like magic.

**Data:** [handwritten digits](data/README.md) by Alpaydin and Kaynak, CC BY 4.0.

## Licence

MIT. See [LICENSE](LICENSE).

---

Built by [Martins Oyedele](https://wmars.live) in Lagos, Nigeria.
