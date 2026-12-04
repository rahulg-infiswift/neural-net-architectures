"""
The same RNN in PyTorch, used for sequence CLASSIFICATION (many-to-one).

Part 1: prove that nn.RNN is just the loop from rnn_step_by_step.py.
Part 2: train it to classify a noisy wave as sine / square / sawtooth.
        The RNN reads the whole sequence, then we classify from the LAST
        hidden state, which acts as a summary of everything it has seen.

Run:  python 03_rnn/rnn_pytorch.py
"""

import math

import torch
import torch.nn as nn

torch.manual_seed(0)

# ---------------------------------------------------------------------------
# Part 1: nn.RNN == a for-loop over time
# ---------------------------------------------------------------------------
print("=== Part 1: nn.RNN vs a hand-written loop ===")
rnn = nn.RNN(input_size=3, hidden_size=5, batch_first=True)
x = torch.randn(2, 7, 3)                                   # (batch, time, features)
out, h_last = rnn(x)                                       # out: (B, T, H), h_last: (1, B, H)

W_ih, W_hh = rnn.weight_ih_l0, rnn.weight_hh_l0
b_ih, b_hh = rnn.bias_ih_l0, rnn.bias_hh_l0
h = torch.zeros(2, 5)
manual = []
for t in range(x.shape[1]):
    h = torch.tanh(x[:, t] @ W_ih.T + b_ih + h @ W_hh.T + b_hh)
    manual.append(h)
manual = torch.stack(manual, dim=1)

print(f"out shape {tuple(out.shape)}, h_last shape {tuple(h_last.shape)}")
print(f"max |nn.RNN - manual loop| = {(out - manual).abs().max().item():.2e}  (should be ~0)")
print(f"last step of `out` equals h_last: {torch.allclose(out[:, -1], h_last[0])}")


# ---------------------------------------------------------------------------
# Part 2: classify wave shapes
# ---------------------------------------------------------------------------
CLASSES = ["sine", "square", "sawtooth"]


def make_batch(batch_size, seq_len=40):
    labels = torch.randint(0, 3, (batch_size,))
    freq = torch.empty(batch_size, 1).uniform_(0.15, 0.5)
    phase = torch.empty(batch_size, 1).uniform_(0, 2 * math.pi)
    t = torch.arange(seq_len).float()[None, :]
    angle = freq * t + phase
    sine = torch.sin(angle)
    square = torch.sign(sine)
    saw = 2 * ((angle / (2 * math.pi)) % 1.0) - 1
    waves = torch.stack([sine, square, saw], dim=1)        # (B, 3, T)
    x = waves[torch.arange(batch_size), labels]            # pick one shape per sample
    x = x + 0.25 * torch.randn_like(x)                     # noise so it is not trivial
    return x.unsqueeze(-1), labels                         # (B, T, 1), (B,)


class WaveClassifier(nn.Module):
    def __init__(self, hidden_size=32):
        super().__init__()
        self.rnn = nn.RNN(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, len(CLASSES))   # a plain FFN on top

    def forward(self, x):
        _, h_last = self.rnn(x)                            # ignore per-step outputs
        return self.head(h_last[0])                        # (B, classes)


print("\n=== Part 2: classify sine / square / sawtooth ===")
model = WaveClassifier()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = nn.CrossEntropyLoss()

for step in range(1, 1201):
    x, y = make_batch(64)
    logits = model(x)
    loss = loss_fn(logits, y)
    opt.zero_grad()
    loss.backward()                                        # autograd does BPTT for us
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 200 == 0:
        acc = (logits.argmax(1) == y).float().mean().item()
        print(f"step {step:5d}  loss {loss.item():.4f}  batch acc {acc:.2%}")

model.eval()
with torch.no_grad():
    x, y = make_batch(2000)
    acc = (model(x).argmax(1) == y).float().mean().item()
    print(f"\nTest accuracy on 2000 new sequences: {acc:.2%}  (chance = 33%)")

    # Bonus: an RNN handles any sequence length with the same weights
    x_long, y_long = make_batch(1000, seq_len=80)
    acc_long = (model(x_long).argmax(1) == y_long).float().mean().item()
    print(f"Same model on sequences TWICE as long (80 steps): {acc_long:.2%}")
