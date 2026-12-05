"""
The same training loop in PyTorch: Dataset, DataLoader, epochs and steps.
Then what changes for sequences (RNN): batches are (B, T, F) and only B is shuffled.

Run:  python 00_training_basics/batching_pytorch.py
"""

import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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


# ---------------------------------------------------------------------------
print("=" * 72)
print("PART 1: FFN. The standard loop: for epoch -> for batch -> one step")
print("=" * 72)

X, y = make_spirals()
dataset = TensorDataset(X, y)                       # sample i = (X[i], y[i])
B = 32
loader = DataLoader(dataset, batch_size=B, shuffle=True)   # new random order every epoch

print(f"N = {len(dataset)} samples, B = {B}")
print(f"len(loader) = {len(loader)} steps per epoch  (= ceil({len(dataset)}/{B}) = {math.ceil(len(dataset) / B)})")
sizes = [len(xb) for xb, _ in loader]
print(f"batch sizes in one epoch: {sizes[:3]} ... {sizes[-2:]}   (drop_last=True would skip the 24)")

model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 3))
loss_fn = nn.CrossEntropyLoss()                     # reduction='mean' by default: average over the batch
opt = torch.optim.SGD(model.parameters(), lr=0.5)

updates = 0
for epoch in range(1, 101):
    for xb, yb in loader:                           # xb: (32, 2) -> the FFN sees a (B, F) batch
        logits = model(xb)                          # all 32 samples, same weights, one matrix op
        loss = loss_fn(logits, yb)                  # ONE number: the mean of 32 losses
        opt.zero_grad()                             # clear the previous step's gradients
        loss.backward()                             # d(mean loss)/dW for every weight
        opt.step()                                  # ONE update
        updates += 1
    if epoch in (1, 10, 50, 100):
        with torch.no_grad():
            acc = (model(X).argmax(1) == y).float().mean()
        print(f"epoch {epoch:3d}  updates so far {updates:5d}  last batch loss {loss.item():.3f}  acc {acc:.2%}")

print("""
* An epoch is the outer loop; a step is the inner loop body.
* opt.step() ran once per batch: 19 per epoch, 1900 in total.
* opt.zero_grad() matters: PyTorch ADDS new gradients to old ones until you clear them.
  (That is also how gradient accumulation works: skip zero_grad/step for k batches
  to get the effect of a k-times larger batch.)""")

# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("PART 2: RNN. Batches are (B, T, F). Shuffle along B, never along T")
print("=" * 72)

# 500 sequences, each 20 steps long, 1 feature: 20 random numbers sorted either
# rising (label 1) or falling (label 0). Both classes contain the same kind of values;
# only their ORDER tells them apart.
N, T = 500, 20
vals = torch.rand(N, T).sort(dim=1).values                 # rising
labels = torch.randint(0, 2, (N,))
vals[labels == 0] = vals[labels == 0].flip(1)              # falling
seqs = vals.unsqueeze(-1)                                  # (N, T, 1)

seq_loader = DataLoader(TensorDataset(seqs, labels), batch_size=32, shuffle=True)
xb, yb = next(iter(seq_loader))
print(f"dataset tensor: {tuple(seqs.shape)}   = (N sequences, T steps, F features)")
print(f"one batch:      {tuple(xb.shape)}    = (B, T, F)")
print("shuffle=True picked 32 random SEQUENCES. Inside each one the steps are still in order:")
for i in range(3):
    vals = xb[i, :5, 0].tolist()
    trend = "rising" if yb[i] == 1 else "falling"
    print(f"  sequence {i}: {[round(v, 2) for v in vals]} ...  ({trend})")

rnn = nn.RNN(input_size=1, hidden_size=16, batch_first=True)
head = nn.Linear(16, 2)
opt = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), lr=0.01)

for epoch in range(1, 6):
    for xb, yb in seq_loader:
        out, h_last = rnn(xb)                       # h starts at 0 for EVERY batch (no h0 passed)
        loss = loss_fn(head(h_last[0]), yb)         # many-to-one: classify from the last h
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (head(rnn(seqs)[1][0]).argmax(1) == labels).float().mean()
    print(f"epoch {epoch}  acc {acc:.2%}")

# What if we shuffled along T as well?
perm = torch.randperm(T)
with torch.no_grad():
    acc_scrambled = (head(rnn(seqs[:, perm])[1][0]).argmax(1) == labels).float().mean()
print(f"\nSame trained RNN, but with the time steps of every sequence shuffled: acc {acc_scrambled:.2%}  (coin flip)")
print("Shuffling T destroys the signal, because 'rising or falling' only exists in the order.")
print("For an FFN there is no T axis: each sample is one vector, so shuffling samples is all there is.")
