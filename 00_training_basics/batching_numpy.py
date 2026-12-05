"""
Batches, steps and epochs, from scratch in NumPy.

Vocabulary used below:
    sample  one training example (here: one 2D point and its class)
    batch   the B samples used for ONE weight update
    step    one update:  forward on the batch -> mean loss -> backward -> W -= lr * grad
    epoch   one pass over the whole training set = ceil(N / B) steps,
            with the samples shuffled again at the start of every epoch

Part 1 proves that one step on a batch of 32 makes ONE update, from the
average of the 32 per-sample gradients.
Part 2 trains the same MLP on the same data three ways:
    full-batch GD   B = N   -> 1 update per epoch
    SGD             B = 1   -> N updates per epoch
    mini-batch SGD  B = 32  -> ceil(N/32) updates per epoch

Run:  python 00_training_basics/batching_numpy.py
Outputs: outputs/batching_loss_curves.png
"""

import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)


# --- the same data and model as 01_feedforward/ffn_numpy.py (smaller hidden layer) ---

def make_spirals(rng, n_per_class=200, n_classes=3, noise=0.2):
    X, y = [], []
    for c in range(n_classes):
        r = np.linspace(0.0, 1, n_per_class)
        theta = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.normal(0, noise, n_per_class)
        X.append(np.c_[r * np.sin(theta), r * np.cos(theta)])
        y.append(np.full(n_per_class, c))
    return np.vstack(X), np.concatenate(y)


def init_params(rng, n_in=2, n_hidden=32, n_out=3):
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }


def loss_and_grads(P, X, y, reduction="mean"):
    """Forward + backward on a batch. Returns the batch loss and dLoss/dW for every weight."""
    z1 = X @ P["W1"] + P["b1"]
    h = np.maximum(0, z1)
    logits = h @ P["W2"] + P["b2"]
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)

    n = len(y)
    per_sample = -np.log(p[np.arange(n), y] + 1e-12)       # one loss value per sample
    d = p.copy()
    d[np.arange(n), y] -= 1                                # dLoss_i/dlogits_i for each sample
    if reduction == "mean":
        loss, d = per_sample.mean(), d / n                 # <- the "/ n" IS the averaging
    else:
        loss = per_sample.sum()

    dh = d @ P["W2"].T
    dz1 = dh * (z1 > 0)
    grads = {"W1": X.T @ dz1, "b1": dz1.sum(0), "W2": h.T @ d, "b2": d.sum(0)}
    return loss, grads


def accuracy(P, X, y):
    h = np.maximum(0, X @ P["W1"] + P["b1"])
    return ((h @ P["W2"] + P["b2"]).argmax(1) == y).mean()


rng = np.random.default_rng(0)
X, y = make_spirals(rng)
N = len(X)

# ---------------------------------------------------------------------------
print("=" * 72)
print("PART 1: one step on a batch of 32 = ONE update, from the AVERAGE gradient")
print("=" * 72)

P = init_params(np.random.default_rng(1))
idx = rng.choice(N, 32, replace=False)
Xb, yb = X[idx], y[idx]

# (a) the normal way: mean loss over the batch, one backward pass
_, g_batch = loss_and_grads(P, Xb, yb, reduction="mean")

# (b) the slow way: 32 separate backward passes, one per sample, then average them
g_each = [loss_and_grads(P, Xb[i:i + 1], yb[i:i + 1])[1] for i in range(32)]
g_avg = {k: np.mean([g[k] for g in g_each], axis=0) for k in P}

# (c) sum instead of mean
_, g_sum = loss_and_grads(P, Xb, yb, reduction="sum")

diff = max(np.abs(g_batch[k] - g_avg[k]).max() for k in P)
ratio = np.abs(g_sum["W2"]).sum() / np.abs(g_batch["W2"]).sum()
print(f"max |grad(mean loss) - mean(32 per-sample grads)| = {diff:.1e}   (identical)")
print(f"size of grad(sum loss) / size of grad(mean loss)  = {ratio:.1f}       (= B)")
print("All 32 samples were run through the SAME weights. Then a single update:")
print("    W <- W - lr * grad(mean loss)")
print("With the sum, the gradient grows with B, so lr would have to change whenever B does.")

# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("PART 2: the same model trained three ways, 100 epochs each")
print("=" * 72)


def train(B, lr, epochs=100, seed=1, verbose=False):
    rng = np.random.default_rng(seed)
    P = init_params(np.random.default_rng(seed))      # same starting weights for every run
    steps_per_epoch = int(np.ceil(N / B))
    history, n_updates = [], 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(N)                     # reshuffle every epoch
        for s in range(steps_per_epoch):
            batch = order[s * B:(s + 1) * B]           # the last batch may be smaller
            loss, g = loss_and_grads(P, X[batch], y[batch])
            for k in P:
                P[k] -= lr * g[k]                      # ONE update per batch
            n_updates += 1
            if verbose and epoch == 1 and (s < 3 or s == steps_per_epoch - 1):
                print(f"  epoch 1  step {s + 1:2d}/{steps_per_epoch}  batch of {len(batch):2d}  "
                      f"first indices {batch[:5]}  loss {loss:.3f}")
            elif verbose and epoch == 1 and s == 3:
                print("  ...")
        full_loss, _ = loss_and_grads(P, X, y)         # loss on the whole set, for the curve
        history.append((n_updates, full_loss))
    return P, history, steps_per_epoch


print(f"N = {N} samples.  Mini-batch run, B = 32: epoch 1 step by step")
print("(the indices are random: the batches are a fresh shuffle, not points 0..31)")
train(32, lr=0.5, epochs=1, verbose=True)
print(f"600 / 32 = 18.75, so the epoch has 19 steps and the last batch holds 600 - 18*32 = 24.\n")

runs = [("full-batch GD", N, 1.0), ("mini-batch B=32", 32, 0.5), ("SGD B=1", 1, 0.05)]
results = {}
print(f"{'method':16s} {'B':>4s} {'lr':>5s} {'steps/epoch':>12s} {'total updates':>14s} "
      f"{'final loss':>11s} {'accuracy':>9s} {'time':>7s}")
for name, B, lr in runs:
    t0 = time.perf_counter()
    P, hist, spe = train(B, lr)
    dt = time.perf_counter() - t0
    results[name] = hist
    print(f"{name:16s} {B:4d} {lr:5.2f} {spe:12d} {hist[-1][0]:14d} "
          f"{hist[-1][1]:11.4f} {accuracy(P, X, y):9.2%} {dt:6.1f}s")

print("""
Same data, same model, same number of epochs (every sample seen 100 times):
  * full-batch makes only 100 updates. Each one is exact, but there are too few.
  * B=1 makes 60,000 noisy updates, needs a small lr, and its Python loop is slowest.
  * B=32 is the usual compromise: enough updates, each averaged over 32 samples,
    and the 32 samples are computed together as one matrix multiply.
The epoch count is the same for all three. What differs is how many times the weights move.""")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, hist in results.items():
        upd, loss = zip(*hist)
        a1.plot(range(1, len(loss) + 1), loss, label=name)
        a2.plot(upd, loss, label=name)
    a1.set(title="Loss vs epochs (same data seen)", xlabel="epoch", ylabel="training loss", yscale="log")
    a2.set(title="Loss vs weight updates (steps)", xlabel="number of updates", xscale="log", yscale="log")
    for a in (a1, a2):
        a.legend(); a.grid(alpha=0.3)
    path = OUT / "batching_loss_curves.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nSaved plot to {path}")
except ImportError:
    print("matplotlib not installed, skipping plot")
