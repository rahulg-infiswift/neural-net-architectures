"""
A vanilla RNN trained from scratch in NumPy, including backprop through time.

Task (dummy data): predict the next value of a sine wave.
Every sequence has a random frequency and phase. Seeing only the current value
x_t is NOT enough: sin = 0.5 could be going up or down, and the step size
depends on the frequency. The network has to use its memory of the earlier
values to work that out. That is exactly what an RNN is for.

Model (many-to-many: one prediction per time step):
    h_t = tanh(W_x x_t + W_h h_{t-1} + b_h)
    y_t = W_y h_t + b_y              (prediction of x_{t+1})

Run:  python 03_rnn/rnn_numpy.py
Outputs: outputs/rnn_numpy_sine.png
"""

from pathlib import Path

import numpy as np

rng = np.random.default_rng(42)
OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Dummy data
# ---------------------------------------------------------------------------
def make_batch(batch_size, seq_len):
    """Returns inputs X (B, T, 1) and targets Y (B, T, 1) where Y[:, t] = X[:, t+1]."""
    freq = rng.uniform(0.1, 0.4, size=(batch_size, 1))
    phase = rng.uniform(0, 2 * np.pi, size=(batch_size, 1))
    t = np.arange(seq_len + 1)[None, :]
    wave = np.sin(freq * t + phase)                       # (B, T+1)
    X = wave[:, :-1, None]
    Y = wave[:, 1:, None]
    return X, Y


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class NumpyRNN:
    def __init__(self, input_size, hidden_size, output_size):
        s = 1 / np.sqrt(hidden_size)
        self.p = {
            "W_x": rng.uniform(-s, s, (hidden_size, input_size)),
            "W_h": rng.uniform(-s, s, (hidden_size, hidden_size)),
            "b_h": np.zeros(hidden_size),
            "W_y": rng.uniform(-s, s, (output_size, hidden_size)),
            "b_y": np.zeros(output_size),
        }

    def forward(self, X, h0=None):
        """X: (B, T, input). Keeps every hidden state because backprop needs them."""
        p = self.p
        B, T, _ = X.shape
        h = np.zeros((B, p["W_h"].shape[0])) if h0 is None else h0
        self.X = X
        self.hs = [h]                                      # hs[0] = h_0, hs[t+1] = h_t
        ys = []
        for t in range(T):
            h = np.tanh(X[:, t] @ p["W_x"].T + h @ p["W_h"].T + p["b_h"])
            self.hs.append(h)
            ys.append(h @ p["W_y"].T + p["b_y"])
        return np.stack(ys, axis=1)                        # (B, T, output)

    def backward(self, dY):
        """
        Backprop through time (BPTT).

        The unrolled RNN is just a deep feed-forward network whose layers all
        share the same weights. So we walk BACKWARDS over time:
          - the gradient arriving at h_t comes from two places:
                1. this step's output y_t
                2. the next step's hidden state h_{t+1}   (dh_next)
          - because the weights are shared, their gradients are SUMMED over all steps.
        """
        p = self.p
        g = {k: np.zeros_like(v) for k, v in p.items()}
        B, T, _ = dY.shape
        dh_next = np.zeros_like(self.hs[0])
        for t in reversed(range(T)):
            h, h_prev = self.hs[t + 1], self.hs[t]
            # output layer
            g["W_y"] += dY[:, t].T @ h
            g["b_y"] += dY[:, t].sum(0)
            # total gradient on h_t = from output + from the future
            dh = dY[:, t] @ p["W_y"] + dh_next
            # through tanh: d tanh(a)/da = 1 - tanh(a)^2
            da = dh * (1 - h ** 2)
            g["W_x"] += da.T @ self.X[:, t]
            g["W_h"] += da.T @ h_prev
            g["b_h"] += da.sum(0)
            # pass gradient to h_{t-1}. This multiplication by W_h at every step
            # is why gradients vanish (|W_h| small) or explode (|W_h| large).
            dh_next = da @ p["W_h"]
        return g


def mse_loss(pred, target):
    diff = pred - target
    return (diff ** 2).mean(), 2 * diff / diff.size


# ---------------------------------------------------------------------------
# Gradient check: proves the BPTT code above is correct.
# Nudge each weight a tiny bit, measure how the loss changes numerically,
# and compare with the analytical gradient from backward().
# ---------------------------------------------------------------------------
def gradient_check():
    model = NumpyRNN(1, 4, 1)
    X, Y = make_batch(2, 5)
    loss, dY = mse_loss(model.forward(X), Y)
    grads = model.backward(dY)
    eps = 1e-5
    worst = 0.0
    for name, param in model.p.items():
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            lp, _ = mse_loss(model.forward(X), Y)
            param[idx] = old - eps
            lm, _ = mse_loss(model.forward(X), Y)
            param[idx] = old
            num = (lp - lm) / (2 * eps)
            rel = abs(num - grads[name][idx]) / max(1e-8, abs(num) + abs(grads[name][idx]))
            worst = max(worst, rel)
    status = "OK" if worst < 1e-5 else "MISMATCH"
    print(f"Gradient check: worst relative error = {worst:.2e}  [{status}]")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train():
    model = NumpyRNN(input_size=1, hidden_size=32, output_size=1)
    # Adam optimiser in a few lines (plain SGD also works, just slower)
    m = {k: np.zeros_like(v) for k, v in model.p.items()}
    v = {k: np.zeros_like(v) for k, v in model.p.items()}
    lr, b1, b2 = 5e-3, 0.9, 0.999

    for step in range(1, 1501):
        X, Y = make_batch(batch_size=32, seq_len=30)
        loss, dY = mse_loss(model.forward(X), Y)
        g = model.backward(dY)

        # gradient clipping: standard RNN trick against exploding gradients
        norm = np.sqrt(sum((gi ** 2).sum() for gi in g.values()))
        if norm > 1.0:
            g = {k: gi / norm for k, gi in g.items()}

        for k in model.p:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
            m_hat = m[k] / (1 - b1 ** step)
            v_hat = v[k] / (1 - b2 ** step)
            model.p[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        if step % 250 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss:.5f}")
    return model


def baseline_loss():
    """What if we just predicted 'next value = current value'? A useful floor to beat."""
    X, Y = make_batch(512, 30)
    return ((X - Y) ** 2).mean()


def evaluate_and_plot(model):
    X, Y = make_batch(1, 60)
    pred = model.forward(X)

    # Free-running generation: warm up on 20 real values, then feed the model's
    # own predictions back in as the next input. Only possible because the
    # hidden state carries the "where am I in the wave" information.
    warm = 20
    _ = model.forward(X[:, :warm])
    h = model.hs[-1]
    x = pred[:, warm - 1:warm]                       # first generated value
    gen = []
    for _ in range(60 - warm):
        y = model.forward(x, h0=h)
        h = model.hs[-1]
        gen.append(y[0, 0, 0])
        x = y
    print(f"Test loss (teacher forced): {((pred - Y) ** 2).mean():.5f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot")
        return
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(range(1, 61), Y[0, :, 0], "k-", label="true next value")
    ax[0].plot(range(1, 61), pred[0, :, 0], "r--", label="RNN prediction (sees true inputs)")
    ax[0].legend(); ax[0].set_title("One-step-ahead prediction")
    ax[1].plot(range(1, 61), Y[0, :, 0], "k-", label="true")
    ax[1].axvline(warm, color="gray", ls=":")
    ax[1].plot(range(warm + 1, 61), gen, "b--", label="RNN generating from its own outputs")
    ax[1].legend(); ax[1].set_title(f"Free-running after {warm} warm-up steps")
    ax[1].set_xlabel("time step")
    fig.tight_layout()
    path = OUT / "rnn_numpy_sine.png"
    fig.savefig(path, dpi=120)
    print(f"Saved plot to {path}")


if __name__ == "__main__":
    gradient_check()
    print(f"Baseline 'copy current value' loss: {baseline_loss():.5f}  (the RNN should beat this)\n")
    model = train()
    evaluate_and_plot(model)
