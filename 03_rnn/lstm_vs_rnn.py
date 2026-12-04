"""
Why LSTMs exist: the vanishing gradient problem, shown with two experiments.

Part 1 (no training, deterministic):
    How much does the LAST output depend on each EARLIER input?
    We compute |d h_T / d x_t| for t far in the past. If this is ~0, then
    no amount of training can teach the network to use x_t, because the
    learning signal never reaches it.

Part 2 (training): the "remember the first value" task
    x = [ s, n, n, n, ..., n ]   s = +1 or -1 (the signal), n = random noise
    target = s
    The answer is only at t=0, and the network must carry it to the end.
    We make the gap longer and count how many random seeds solve it.

Run:  python 03_rnn/lstm_vs_rnn.py     (about 1 minute on a laptop CPU)
"""

import torch
import torch.nn as nn

HIDDEN = 32


def open_forget_gate(lstm, value):
    """
    Initialise the LSTM forget-gate bias to `value` so it starts at
    sigmoid(value), close to 1, meaning "keep the memory by default".
    PyTorch packs the gate biases as [input | forget | cell | output] and has
    two bias vectors that get added together, so each gets value/2.
    This is standard practice (Jozefowicz et al., 2015). PyTorch's default is 0.
    """
    for name, p in lstm.named_parameters():
        if name.startswith("bias"):
            p.data[HIDDEN:2 * HIDDEN].fill_(value / 2)


def build(kind):
    if kind == "RNN":
        return nn.RNN(1, HIDDEN, batch_first=True)
    lstm = nn.LSTM(1, HIDDEN, batch_first=True)
    if kind == "LSTM (forget gate open)":
        open_forget_gate(lstm, 4.0)
    return lstm


# ---------------------------------------------------------------------------
# Part 1: gradient vs distance
# ---------------------------------------------------------------------------
print("=== Part 1: how much does the final step 'feel' an input t steps back? ===")
print("(mean |d h_T / d x_t|, sequence length 100, untrained networks)\n")
distances = [0, 10, 25, 50, 99]
print(f"{'model':<26}" + "".join(f"{f'{d} back':>10}" for d in distances))
print("-" * (26 + 10 * len(distances)))
for kind in ["RNN", "LSTM (default init)", "LSTM (forget gate open)"]:
    torch.manual_seed(0)
    net = build(kind)
    x = (torch.randn(256, 100, 1) * 0.5).requires_grad_(True)
    out, _ = net(x)
    out[:, -1].sum().backward()
    g = x.grad.abs().mean(0)[:, 0]                       # (T,)
    print(f"{kind:<26}" + "".join(f"{g[99 - d].item():>10.1e}" for d in distances))

print("""
The vanilla RNN's sensitivity collapses to ~1e-20 within 100 steps: on the way
back the gradient is multiplied by W_h and tanh'(.) <= 1 at every step.
An LSTM with default init is not much better! The LSTM only helps when its
forget gate f is close to 1: its cell state is updated by ADDITION,
    c_t = f * c_{t-1} + i * g
so d c_t / d c_{t-1} = f, and with f ~ 1 the gradient passes almost unchanged.
""")


# ---------------------------------------------------------------------------
# Part 2: can it actually learn the long-range task?
# ---------------------------------------------------------------------------
def make_batch(batch_size, seq_len):
    signal = torch.randint(0, 2, (batch_size,)) * 2 - 1          # +1 / -1
    x = torch.randn(batch_size, seq_len, 1) * 0.5                # noise everywhere
    x[:, 0, 0] = signal.float()                                  # signal only at t=0
    return x, (signal > 0).long()


class Classifier(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.seq = build(kind)
        self.head = nn.Linear(HIDDEN, 2)

    def forward(self, x):
        out, _ = self.seq(x)
        return self.head(out[:, -1])                             # many-to-one


def train_and_test(kind, seq_len, seed, steps=600):
    torch.manual_seed(seed)
    model = Classifier(kind)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(steps):
        x, y = make_batch(64, seq_len)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        x, y = make_batch(2000, seq_len)
        return (model(x).argmax(1) == y).float().mean().item()


print("=== Part 2: 'remember the first value' (50% = guessing) ===")
seeds = [0, 1, 2]
print(f"{'gap':>5} | {'RNN acc per seed':<24} | {'LSTM (forget open) acc per seed':<32}")
print("-" * 68)
for L in [20, 50, 100]:
    rnn = [train_and_test("RNN", L, s) for s in seeds]
    lstm = [train_and_test("LSTM (forget gate open)", L, s) for s in seeds]
    fmt = lambda accs: "  ".join(f"{a:>5.0%}" for a in accs)
    print(f"{L:>5} | {fmt(rnn):<24} | {fmt(lstm):<32}", flush=True)

print("""
Expect the RNN to be fine on short gaps and to fall to ~50% on long ones,
while the LSTM keeps solving them. Training is stochastic: an RNN occasionally
gets lucky, and an LSTM occasionally needs more steps. That is why we show
several seeds rather than one number. (A score well BELOW 50% is still a
failure: the model latched onto a wrong rule instead of the signal.)
""")
