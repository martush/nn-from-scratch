import math
import unittest
from math import exp

from micrograd.engine import Value

# Run from the repository root:
#   python -m micrograd.test_engine      (no extra dependencies)
#   python -m pytest micrograd           (if pytest is installed)
# The PyTorch comparison is skipped when torch isn't installed.


##################### Test Single Operations #############################

# Test if gradient estimation works correctly for addition (simplest case)
def test_add():
    a = Value(2.0)
    b = Value(3.0)
    c = a + b
    c.backward()

    assert a.grad == 1.0
    assert b.grad == 1.0


# Test if gradient estimation works correctly for multiplication
def test_mult():
    a = Value(2.0)
    b = Value(3.0)
    c = a * b
    c.backward()

    assert a.grad == 3.0 #b
    assert b.grad == 2.0 #a


##################### Test Chain Operations #############################

# `a` feeds two branches (a*b and +a), so its gradient must be the sum of both
# contributions: dc/da = b + 1. Overwriting instead of accumulating would give 1 or b.
def test_chain_rule():
    a = Value(5.0)
    b = Value(10.0)
    c = a * b + a
    c.backward()

    # Assert it returns the same as manually calculated derivative
    assert a.grad == b.data + 1
    assert b.grad == a.data


# Same node on both sides of one operation: d(a+a)/da = 2, d(a*a)/da = 2a
def test_same_node_twice():
    a = Value(3.0)
    (a + a).backward()
    assert a.grad == 2.0

    a = Value(3.0)
    (a * a).backward()
    assert a.grad == 6.0


##################### Generalised checker #############################
# The below compares the gradient from the engine vs a generalised approximation
# Of a function derivative
# The gradients should be very close (however, will not be equal as one is an approximation)

def f(x):
    '''Quadratic function'''
    return 4*x**2 - 5*x + 5

def f2(x):
    '''Sigmoid function'''
    return exp(x) / (1 + exp(x))

# Central difference error ~ h**2 (truncation) + eps/h (round-off, eps ~ 1e-16).
# h = 1e-6 keeps both around 1e-10; the previous h = 1e-14 let round-off dominate (errors ~1e-3).
h = 1e-6
# Expected error is ~1e-10 times |f|, so 1e-6 leaves ample margin without hiding real mistakes.
FD_TOL = 1e-6

def symmetrical_gradient(f, x):
    return (f(x+h) - f(x-h)) / (2*h)


def test_quadratic_numerical():
    x = Value(4.0)
    f(x).backward()
    assert math.isclose(x.grad, symmetrical_gradient(f, x.data), rel_tol=FD_TOL, abs_tol=FD_TOL)


def test_sigmoid_numerical():
    y = Value(5.0)
    y.sigmoid().backward()
    assert math.isclose(y.grad, symmetrical_gradient(f2, y.data), rel_tol=FD_TOL, abs_tol=FD_TOL)


##################### Softmax + negative log likelihood #############################

data = [0.0, 3.0, -2.0, 1.0]
target = 3

def softmax(logits):
    counts = [x.exp() for x in logits]
    denom = sum(counts)
    return [c / denom for c in counts]

def engine_softmax_nll_grads():
    # Create a list of Values
    logits = [Value(x) for x in data]
    # this is the negative log likelihood loss function
    probs = softmax(logits)
    loss = -probs[target].log()
    loss.backward()
    return [x.grad for x in logits]

# Both sides are float64 and differ only in operation order (a few ulps),
# so 1e-12 is loose enough for rounding but tight enough to catch a wrong formula.
GRAD_TOL = 1e-12


def test_softmax_nll_analytic():
    # Known closed form: d(-log p_target)/d logit_i = p_i - [i == target]
    exps = [exp(x) for x in data]
    expected = [e / sum(exps) - (i == target) for i, e in enumerate(exps)]
    for g, e in zip(engine_softmax_nll_grads(), expected):
        assert math.isclose(g, e, rel_tol=0, abs_tol=GRAD_TOL)


##################### Test Against PyTorch #############################

def test_softmax_nll_against_pytorch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        raise unittest.SkipTest('torch not installed')

    t_logits = torch.tensor(data, dtype=torch.float64, requires_grad=True)
    t_probs = F.softmax(t_logits, dim=0)
    t_loss = -torch.log(t_probs[target])
    t_loss.backward()

    torch_grads = t_logits.grad.tolist()
    for g1, g2 in zip(engine_softmax_nll_grads(), torch_grads):
        assert math.isclose(g1, g2, rel_tol=0, abs_tol=GRAD_TOL)


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items()) if name.startswith('test_') and callable(obj)]
    for test in tests:
        try:
            test()
            print(f'PASS {test.__name__}')
        except unittest.SkipTest as e:
            print(f'SKIP {test.__name__}: {e}')
