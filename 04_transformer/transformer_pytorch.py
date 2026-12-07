"""
A tiny GPT-style transformer in PyTorch, trained to reverse a sequence of digits.

Task (dummy data): the model reads 8 random digits, a separator, and must then
write the same digits backwards, one token at a time:

    input :  3 1 4 1 5 9 2 6 | 6 2 9 5 1 4 1 3
             \\____ given ___/  \\__ predicted __/

It is trained like a language model: at every position, predict the NEXT token,
with a causal mask so it cannot peek ahead. To write the k-th output digit it
must look back at input position 8 - k: a different place for every output.
Attention can jump there directly, and the plot shows it doing so.

Model:  token embedding + position embedding
        -> 2 blocks of [pre-norm multi-head causal attention, pre-norm MLP]
        -> LayerNorm -> Linear to 11 scores (digits 0-9 and the separator)

Run:  python 04_transformer/transformer_pytorch.py     (about 10 s on a laptop CPU)
Outputs: outputs/transformer_attention.png
"""

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)

N_DIGITS, SEP = 8, 10            # 8 digits to reverse; token 10 is the separator "|"
VOCAB = 11
SEQ = 2 * N_DIGITS + 1           # 17 tokens: digits, separator, reversed digits
D, HEADS, LAYERS = 64, 4, 2


def make_batch(n):
    digits = torch.randint(0, 10, (n, N_DIGITS))
    seq = torch.cat([digits, torch.full((n, 1), SEP), digits.flip(1)], dim=1)   # (n, 17)
    return seq[:, :-1], seq[:, 1:]          # input, and the next token at every position


class CausalSelfAttention(nn.Module):
    """The same maths as transformer_numpy.py, for a batch, keeping the attention maps."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D)       # W_q, W_k, W_v packed into one layer
        self.proj = nn.Linear(D, D)          # W_o: mixes the heads
        self.register_buffer("mask", torch.triu(torch.ones(SEQ, SEQ, dtype=torch.bool), 1))
        self.last_attention = None

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = (m.view(B, T, HEADS, D // HEADS).transpose(1, 2) for m in (q, k, v))  # (B, H, T, dh)
        scores = q @ k.transpose(-2, -1) / math.sqrt(D // HEADS)                         # (B, H, T, T)
        scores = scores.masked_fill(self.mask[:T, :T], float("-inf"))
        A = scores.softmax(-1)
        self.last_attention = A.detach()
        out = (A @ v).transpose(1, 2).reshape(B, T, D)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = CausalSelfAttention()
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))       # tokens exchange information
        x = x + self.mlp(self.ln2(x))        # each token computes on its own
        return x


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D)    # what the token is
        self.pos = nn.Embedding(SEQ, D)      # where it is (learned positions)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))         # (B, T, VOCAB): a next-token guess at every position


@torch.no_grad()
def generate(model, digits):
    """Give the digits and the separator, then let the model write one token at a time."""
    seq = torch.cat([digits, torch.full((len(digits), 1), SEP)], dim=1)
    for _ in range(N_DIGITS):
        nxt = model(seq)[:, -1].argmax(-1, keepdim=True)    # its best guess for the next token
        seq = torch.cat([seq, nxt], dim=1)                  # feed its own output back in
    return seq[:, N_DIGITS + 1:]


model = TinyGPT()
print(f"TinyGPT: {sum(p.numel() for p in model.parameters()):,} parameters, "
      f"{LAYERS} blocks, {HEADS} heads, width {D}")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
ANSWER = slice(N_DIGITS, None)           # only score the positions that predict reversed digits

t0 = time.perf_counter()
for step in range(1, 1001):
    x, y = make_batch(128)
    logits = model(x)
    loss = F.cross_entropy(logits[:, ANSWER].reshape(-1, VOCAB), y[:, ANSWER].reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (1, 100, 200, 400, 1000):
        acc = (logits[:, ANSWER].argmax(-1) == y[:, ANSWER]).float().mean()
        print(f"step {step:5d}  loss {loss.item():.4f}  digit accuracy {acc:.1%}")
print(f"trained in {time.perf_counter() - t0:.0f} s")

# --- test on sequences it has never seen (there are 10^8 possible inputs) ---
model.eval()
test = torch.randint(0, 10, (1000, N_DIGITS))
pred = generate(model, test)
exact = (pred == test.flip(1)).all(1).float().mean()
per_digit = (pred == test.flip(1)).float().mean()
print(f"\nGenerating on 1,000 new sequences:  every digit right {exact:.1%},  per digit {per_digit:.1%}")
for row in range(3):
    print(f"  {' '.join(map(str, test[row].tolist()))}  |  {' '.join(map(str, pred[row].tolist()))}")

# --- where does each output position look? ---
example = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
x = torch.cat([example, torch.tensor([[SEP]]), example.flip(1)], dim=1)[:, :-1]
model(x)
labels = [str(t) for t in x[0].tolist()]
labels[N_DIGITS] = "|"

# For the answer positions, which input position gets the most attention (best head, last block)?
A = model.blocks[-1].attn.last_attention[0]                     # (H, T, T)
print("\nLast block: for each answer position, the input position it attends to most")
for h in range(HEADS):
    targets = [int(A[h, N_DIGITS + k].argmax()) for k in range(N_DIGITS)]
    print(f"  head {h + 1}: {targets}")
print(f"  ideal (the digit about to be written): {[N_DIGITS - 1 - k for k in range(N_DIGITS)]}")
print("(Position 8 is the separator. Writing output k means copying input 7 - k.)")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(LAYERS, HEADS, figsize=(3.2 * HEADS, 3.6 * LAYERS), layout="constrained")
    for l, blk in enumerate(model.blocks):
        for h in range(HEADS):
            ax = axes[l, h]
            ax.imshow(blk.attn.last_attention[0, h], cmap="Greys", vmin=0, vmax=1)
            ax.set_xticks(range(len(labels)), labels, fontsize=7)
            ax.set_yticks(range(len(labels)), labels, fontsize=7)
            ax.set_title(f"block {l + 1}, head {h + 1}", fontsize=10)
            if h == 0:
                ax.set_ylabel("token asking (row)")
            if l == LAYERS - 1:
                ax.set_xlabel("token looked at (column)")
    fig.suptitle("Attention maps for 3 1 4 1 5 9 2 6 | 6 2 9 5 1 4 1 3   "
                 "(dark = high weight; upper triangle is masked)", fontsize=11)
    path = OUT / "transformer_attention.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nSaved plot to {path}")
except ImportError:
    print("matplotlib not installed, skipping plot")
