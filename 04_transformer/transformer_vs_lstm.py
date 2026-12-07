"""
Transformer vs RNN vs LSTM on the long-memory task from 03_rnn/lstm_vs_rnn.py.

    x = [ s, n, n, n, ..., n ]   s = +1 or -1 (the signal), n = random noise
    target = s, read from the LAST position

An RNN must carry s through every step, and its gradient fades on the way
back. A transformer's last position can attend to position 0 directly:
the path is one step long whatever the gap.

Same data, 600 training steps, 3 seeds and gradient clipping as in 03. All use Adam;
the recurrent models keep 03's learning rate (5e-3), and the transformer uses 1e-3,
the usual smaller rate for attention models.
Run:  python 04_transformer/transformer_vs_lstm.py     (about 2 minutes on a laptop CPU)
"""

import time

import torch
import torch.nn as nn

HIDDEN = 32


def make_batch(batch_size, seq_len):
    signal = torch.randint(0, 2, (batch_size,)) * 2 - 1
    x = torch.randn(batch_size, seq_len, 1) * 0.5
    x[:, 0, 0] = signal.float()
    return x, (signal > 0).long()


class Recurrent(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind == "RNN":
            self.seq = nn.RNN(1, HIDDEN, batch_first=True)
        else:
            self.seq = nn.LSTM(1, HIDDEN, batch_first=True)
            for name, p in self.seq.named_parameters():          # forget gate open, as in 03
                if name.startswith("bias"):
                    p.data[HIDDEN:2 * HIDDEN].fill_(2.0)
        self.head = nn.Linear(HIDDEN, 2)

    def forward(self, x):
        out, _ = self.seq(x)
        return self.head(out[:, -1])


class Transformer(nn.Module):
    """Two pre-norm blocks from PyTorch's library, with a causal mask so that, like
    the RNN, the last position is the only one that has seen the whole sequence."""

    def __init__(self, max_len=200):
        super().__init__()
        self.inp = nn.Linear(1, HIDDEN)                          # a number -> a vector
        self.pos = nn.Embedding(max_len, HIDDEN)                 # learned positions
        layer = nn.TransformerEncoderLayer(HIDDEN, nhead=4, dim_feedforward=64, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(HIDDEN, 2)

    def forward(self, x):
        T = x.shape[1]
        h = self.inp(x) + self.pos(torch.arange(T))
        mask = nn.Transformer.generate_square_subsequent_mask(T)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.head(h[:, -1])


def train_and_test(kind, seq_len, seed, steps=600):
    torch.manual_seed(seed)
    model = Transformer() if kind == "Transformer" else Recurrent(kind)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3 if kind != "Transformer" else 1e-3)
    for _ in range(steps):
        x, y = make_batch(64, seq_len)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        x, y = make_batch(2000, seq_len)
        return (model(x).argmax(1) == y).float().mean().item()


kinds = ["RNN", "LSTM", "Transformer"]
seeds = [0, 1, 2]
fmt = lambda accs: " ".join(f"{a:>5.0%}" for a in accs)
print("'Remember the first value': accuracy per seed (50% = guessing)\n")
print(f"{'gap':>5} | " + " | ".join(f"{k:<17}" for k in kinds))
print("-" * 66)
t0 = time.perf_counter()
for L in [20, 50, 100]:
    row = [fmt([train_and_test(k, L, s) for s in seeds]) for k in kinds]
    print(f"{L:>5} | " + " | ".join(f"{r:<17}" for r in row), flush=True)
print(f"\n({time.perf_counter() - t0:.0f} s)")

print("""
Path length between position 0 and the last position:
  RNN / LSTM : gap steps (the signal and its gradient pass through every step)
  Transformer: 1 step     (one attention weight connects them directly)
The LSTM's gates make the long path survivable; attention removes it.
The price: attention compares every pair of positions, so its cost grows
with gap², where the RNN's grows with gap.""")
