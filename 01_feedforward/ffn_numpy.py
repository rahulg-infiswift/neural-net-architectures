"""
A feed-forward network (MLP) from scratch in NumPy.

Task (dummy data): classify 2D points from 3 interleaved spirals.
A straight line cannot separate them, so a hidden layer is needed.

Model:  x (2) -> Linear -> ReLU -> Linear -> softmax -> class (3)
    h      = relu(x @ W1 + b1)
    logits = h @ W2 + b2

Run:  python 01_feedforward/ffn_numpy.py
Outputs: outputs/ffn_numpy_spiral.png
"""

from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)


def make_spirals(n_per_class=200, n_classes=3, noise=0.2):
    X, y = [], []
    for c in range(n_classes):
        r = np.linspace(0.0, 1, n_per_class)
        theta = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.normal(0, noise, n_per_class)
        X.append(np.c_[r * np.sin(theta), r * np.cos(theta)])
        y.append(np.full(n_per_class, c))
    return np.vstack(X), np.concatenate(y)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)          # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, n_in, n_hidden, n_out):
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden))   # He init for ReLU
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    def forward(self, X):
        self.X = X
        self.z1 = X @ self.W1 + self.b1           # (N, hidden)
        self.h = np.maximum(0, self.z1)           # ReLU
        return self.h @ self.W2 + self.b2         # logits (N, classes)

    def backward(self, dlogits):
        """Chain rule, layer by layer, from the output back to the input."""
        self.dW2 = self.h.T @ dlogits
        self.db2 = dlogits.sum(0)
        dh = dlogits @ self.W2.T
        dz1 = dh * (self.z1 > 0)                  # ReLU passes gradient only where it was active
        self.dW1 = self.X.T @ dz1
        self.db1 = dz1.sum(0)

    def step(self, lr):
        for name in ["W1", "b1", "W2", "b2"]:
            setattr(self, name, getattr(self, name) - lr * getattr(self, "d" + name))


def cross_entropy(logits, y):
    p = softmax(logits)
    n = len(y)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    dlogits = p.copy()
    dlogits[np.arange(n), y] -= 1                 # gradient of softmax + CE is simply (p - onehot)
    return loss, dlogits / n


X, y = make_spirals()
model = MLP(2, 64, 3)
for epoch in range(1, 3001):
    logits = model.forward(X)
    loss, dlogits = cross_entropy(logits, y)
    model.backward(dlogits)
    model.step(lr=1.0)
    if epoch % 500 == 0 or epoch == 1:
        acc = (logits.argmax(1) == y).mean()
        print(f"epoch {epoch:5d}  loss {loss:.4f}  acc {acc:.2%}")

# For comparison: the same model WITHOUT a hidden layer (a linear classifier)
W = np.zeros((2, 3)); b = np.zeros(3)
for _ in range(3000):
    logits = X @ W + b
    _, d = cross_entropy(logits, y)
    W -= 1.0 * X.T @ d; b -= 1.0 * d.sum(0)
print(f"\nLinear model (no hidden layer) accuracy: {((X @ W + b).argmax(1) == y).mean():.2%}")
print("The hidden layer + non-linearity is what lets the MLP bend its decision boundary.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xx, yy = np.meshgrid(np.linspace(-1.2, 1.2, 300), np.linspace(-1.2, 1.2, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = model.forward(grid).argmax(1).reshape(xx.shape)
    plt.figure(figsize=(6, 6))
    plt.contourf(xx, yy, zz, alpha=0.3, cmap="brg")
    plt.scatter(X[:, 0], X[:, 1], c=y, s=8, cmap="brg")
    plt.title("MLP decision regions on 3 spirals")
    path = OUT / "ffn_numpy_spiral.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    print(f"Saved plot to {path}")
except ImportError:
    print("matplotlib not installed, skipping plot")
