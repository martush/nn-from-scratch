# nn-from-scratch
A minimal neural network library built from first principles: a scalar automatic differentiation engine, neurons, layers, multilayer perceptrons and a plain gradient descent training loop, written in pure Python without a deep learning framework.

It's a learning project, closely following Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and the ideas taught in Stanford's [CS231n](https://cs231n.stanford.edu/).

Training uses only this code. PyTorch appears in one place: an optional test in [`micrograd/test_engine.py`](micrograd/test_engine.py) that compares gradients with PyTorch's, and is skipped if PyTorch isn't installed.

## Quick Start
```bash
git clone https://github.com/martush/nn-from-scratch.git
cd nn-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m micrograd.test_engine            # gradient checks (no extra dependencies)
python -m examples.binary_classification   # train an MLP on the two-moons dataset
```
Run everything from the repository root so that `micrograd` can be imported. The engine itself needs only the standard library; `requirements.txt` covers the examples.

```python
from micrograd.nn import MLP
from micrograd.engine import Value
from micrograd.visualisation import draw_nn

# Create a network: 2 inputs -> 16 hidden -> 16 hidden -> 1 output
model = MLP(2, [16, 16, 1])

# Forward pass
x = [Value(2.0), Value(3.0)]
output = model(x)

# Backward pass
output.backward()

# Example gradient calculated for the first param
print(model.parameters()[0].grad)

# Graph visualisation of the whole network's computation graph
draw_nn(output).render('graph', view=True)
```
`draw_nn` takes a `Value` (here the network's output), not the `MLP` object. Rendering needs the Graphviz system package (`dot`), e.g. `brew install graphviz` or `apt install graphviz`.

## How It Works

### 1. Scalar computation graph ([`engine.py`](micrograd/engine.py))

Every number is wrapped in a `Value`. Each arithmetic operation creates a new `Value` that remembers:
- scalar data
- gradient (`grad`, starts at 0)
- parents in the computation graph (aptly called children in the class :) )
- a small `_backward` function that applies the local derivative of that operation (chain rule)

So an expression builds a directed graph of scalars as it's evaluated.

```python
a = Value(2.0)
b = Value(3.0)
# build computation graph
c = a * b + a ** 2
# compute gradients via backprop
c.backward()

print(a.grad)  # dc/da = b + 2a = 7.0
print(b.grad)  # dc/db = a = 2.0
```

Supports: `+, -, *, /, **` (number exponents), `tanh(), relu(), sigmoid(), exp(), log()`. A plain number can appear on the left of `+` and `*` (e.g. `2 * a`), but not of `-` or `/`.

### 2. Backpropagation: reverse topological order

`backward()` first sorts the graph topologically (every node appears after all the nodes it was computed from), sets the output's gradient to 1, then walks that list in reverse, calling each node's `_backward`. Reverse order guarantees a node's gradient is complete before it is passed further back.

### 3. Gradient accumulation

Each `_backward` adds (`+=`) to its parents' gradients rather than overwriting them. That matters whenever a value is used more than once: in `c = a * b + a`, `a` receives `b` from the multiplication and `1` from the addition, so `dc/da = b + 1`. The same is true for weights shared across many training examples in one loss.

Because gradients accumulate, they must be reset to zero before each new backward pass (see the training loop below).

### 4. Neural networks ([`nn.py`](micrograd/nn.py))

- **Neuron**: weights and a bias (initialised uniformly in [-1, 1]), computes `w·x + b`, optionally followed by `tanh`
- **Layer**: a list of neurons sharing the same inputs
- **MLP**: multilayer perceptron, a stack of layers

`MLP(nin, [n1, n2, ..., nout])` builds any number of layers of any width. Hidden layers use `tanh`; the output layer is linear (logits).

### 5. Training loop
```python
# 1. Forward pass
loss = sum((model(x) - y)**2 for x, y in data)

# 2. Backward pass
for p in model.parameters():
    p.grad = 0.0
loss.backward()

# 3. Update weights
for p in model.parameters():
    p.data -= learning_rate * p.grad
```

### 6. Visualisation ([`visualisation.py`](micrograd/visualisation.py))
`draw_nn(value)` draws the computation graph that produced `value`, showing each node's data and gradient. Called on a network's output, it shows the whole network; called on a loss, it also includes the data and loss calculation.

## Examples

| File | Description |
| --- | --- |
| [`basic_usage.py`](examples/basic_usage.py) | Small computation `L = (a*b + c) * f`, backpropagation, and a graph of the result |
| [`binary_classification.py`](examples/binary_classification.py) | MLP (2 → 16 → 16 → 1) on scikit-learn's two-moons dataset, with prediction and decision-boundary plots |
| [`xor_classifier.py`](examples/xor_classifier.py) | Four synthetic points with +1/-1 targets, small MLP, step-by-step gradient descent |
| [`multi_class_classification.py`](examples/multi_class_classification.py) | Three synthetic clusters, softmax + negative log likelihood loss |
| [`linear_regression.py`](examples/linear_regression.py) | Fits five points from y = 2x + 1 with a 1 → 8 → 1 MLP; shows that a network with a tanh hidden layer and a linear output can approximate a line, and prints the predictions next to the targets |

Run any of them as a module from the repository root, e.g. `python -m examples.xor_classifier`. Examples that plot or render graphs open windows (`binary_classification`) or need Graphviz (`basic_usage`, `xor_classifier`). Only `binary_classification` sets random seeds, so the others give different numbers on each run.

### Example: Binary Classification (Moons)
```bash
# run from the repository root (nn-from-scratch)
python -m examples.binary_classification
```
Output with the fixed seeds in the script (100 steps, about half a minute on a laptop, since every scalar is a Python object):
```
Number of parameters: 337
step   0 | loss 1.8107 | acc 0.69
step  20 | loss 0.2269 | acc 0.92
step  40 | loss 0.1589 | acc 0.97
step  60 | loss 0.1291 | acc 0.97
step  80 | loss 0.1116 | acc 0.98
step  99 | loss 0.1002 | acc 0.99
```
`acc` is **training accuracy**, measured on the same 100 points the model is trained on. There is no held-out test set, so it shows the model can fit the data, not how well it generalises. Exact numbers can differ with other library versions.

## Tests

[`micrograd/test_engine.py`](micrograd/test_engine.py) checks the engine's gradients:
- hand-derived gradients for `+`, `*` and a chained expression
- gradient accumulation when a value is reused (`a * b + a`, `a + a`, `a * a`)
- central finite differences for a quadratic and the sigmoid (step `h = 1e-6`, tolerance `1e-6`)
- softmax + negative log likelihood against its closed form `p_i - [i == target]`
- the same softmax loss against PyTorch (float64, tolerance `1e-12`), skipped without PyTorch

```bash
python -m micrograd.test_engine     # plain Python runner
python -m pytest micrograd          # if pytest is installed
pip install torch                   # optional, enables the PyTorch comparison
```

## Project Structure
```
nn-from-scratch/
├── micrograd/
│   ├── engine.py                       # Autograd engine (Value class)
│   ├── nn.py                           # Neural network components (Neuron, Layer, MLP)
│   ├── test_engine.py                  # Gradient checks (hand-derived, finite differences, optional PyTorch)
│   └── visualisation.py                # Graphviz drawing of a computation graph
├── examples/
│   ├── basic_usage.py                  # Simple computation, backpropagation and a graph to visualise it
│   ├── binary_classification.py        # Non-linear binary classification on an sklearn dataset
│   ├── linear_regression.py            # Small MLP fitted to points on a straight line
│   ├── multi_class_classification.py   # Softmax + NLL on three synthetic clusters
│   └── xor_classifier.py               # Basic classifier using synthetic data and predicting +1 or -1 outputs
├── __init__.py                         # Version and author
├── requirements.txt
├── LICENSE
└── README.md
```

## Limitations

This is a learning project, not production code:
- Scalar based, so slow: one Python object per number
- No GPU support
- No advanced optimisers (Adam, RMSprop)
- No convolutions or recurrent layers
- No train/test split in the examples
- Minimal error handling

For real work, please use a real library - PyTorch, TensorFlow, or JAX!

## Inspiration

- Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd)
- Stanford [CS231n](https://cs231n.stanford.edu/): Deep Learning for Computer Vision

## Version

**v0.1.0** - Minimal working neural network with autograd

## License

GPL-3.0, see [LICENSE](LICENSE).
