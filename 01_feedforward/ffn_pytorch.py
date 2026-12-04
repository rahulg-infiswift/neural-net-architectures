"""
The same MLP as ffn_numpy.py, in PyTorch. Compare the two side by side:
nn.Linear holds W and b, autograd replaces backward(), and the optimiser
replaces step().

Run:  python 01_feedforward/ffn_pytorch.py
"""

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
rng = np.random.default_rng(0)


def make_spirals(n_per_class=200, n_classes=3, noise=0.2):
    X, y = [], []
    for c in range(n_classes):
        r = np.linspace(0.0, 1, n_per_class)
        theta = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.normal(0, noise, n_per_class)
        X.append(np.c_[r * np.sin(theta), r * np.cos(theta)])
        y.append(np.full(n_per_class, c))
    return torch.tensor(np.vstack(X), dtype=torch.float32), torch.tensor(np.concatenate(y))


X, y = make_spirals()

model = nn.Sequential(
    nn.Linear(2, 64),   # W1, b1
    nn.ReLU(),
    nn.Linear(64, 3),   # W2, b2  -> logits
)
print(model)
print(f"parameters: {sum(p.numel() for p in model.parameters())}\n")

opt = torch.optim.SGD(model.parameters(), lr=1.0)
loss_fn = nn.CrossEntropyLoss()          # softmax + cross-entropy in one

for epoch in range(1, 3001):
    logits = model(X)                    # forward
    loss = loss_fn(logits, y)
    opt.zero_grad()
    loss.backward()                      # backward: autograd computes every gradient
    opt.step()                           # W -= lr * dW for every parameter
    if epoch % 500 == 0 or epoch == 1:
        acc = (logits.argmax(1) == y).float().mean().item()
        print(f"epoch {epoch:5d}  loss {loss.item():.4f}  acc {acc:.2%}")
