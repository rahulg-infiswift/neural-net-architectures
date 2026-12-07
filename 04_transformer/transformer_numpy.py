"""
A transformer block from scratch in NumPy, proven equal to PyTorch's.

One block = two sub-layers, each wrapped in "add the input back, then normalise":

    x = LayerNorm(x + MultiHeadAttention(x))     tokens exchange information
    x = LayerNorm(x + FeedForward(x))            each token thinks on its own

The feed-forward part is exactly the MLP from 01_feedforward, applied to
every token separately with the same weights.

This file does the forward pass by hand, copies the weights from
nn.TransformerEncoderLayer and checks that both give the same numbers.
Training uses autograd (transformer_pytorch.py): the backward pass is the
chain rule again, as in 01 and 03, only longer.

Run:  python 04_transformer/transformer_numpy.py
"""

import numpy as np
import torch
import torch.nn as nn

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)
torch.manual_seed(0)

T, D, H, FF = 5, 16, 4, 32        # tokens, model width, heads, feed-forward width
DH = D // H                        # width of each head


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def layer_norm(x, gamma, beta, eps=1e-5):
    """Normalise each token's vector to mean 0, variance 1, then scale and shift."""
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta


def multi_head_attention(x, p, causal=False, verbose=False):
    """x: (T, D). Weights are stored (in, out), so a layer is x @ W + b."""
    q = x @ p["Wq"] + p["bq"]                               # (T, D)
    k = x @ p["Wk"] + p["bk"]
    v = x @ p["Wv"] + p["bv"]
    # split D into H heads of width DH: (T, D) -> (H, T, DH)
    split = lambda m: m.reshape(T, H, DH).transpose(1, 0, 2)
    q, k, v = split(q), split(k), split(v)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(DH)         # (H, T, T): one attention map per head
    if causal:
        scores = np.where(np.triu(np.ones((T, T), bool), 1), -np.inf, scores)
    A = softmax(scores)
    heads = A @ v                                           # (H, T, DH)
    concat = heads.transpose(1, 0, 2).reshape(T, D)         # glue the heads back side by side
    out = concat @ p["Wo"] + p["bo"]                        # mix the heads
    if verbose:
        print(f"  x {x.shape} -> q, k, v {(T, D)} -> split into {H} heads {q.shape}")
        print(f"  scores per head {scores.shape} -> softmax -> weights @ v {heads.shape}")
        print(f"  concat heads {concat.shape} -> output projection {out.shape}")
    return out, A


def block(x, p, causal=False, verbose=False):
    a, A = multi_head_attention(x, p, causal, verbose)
    x = layer_norm(x + a, p["g1"], p["b1"])                 # residual + norm
    f = np.maximum(0, x @ p["W1"] + p["c1"]) @ p["W2"] + p["c2"]   # the FFN from 01, per token
    x = layer_norm(x + f, p["g2"], p["b2"])                 # residual + norm
    return x, A


# ---------------------------------------------------------------------------
print("=" * 72)
print("Copy the weights out of PyTorch's own transformer layer")
print("=" * 72)
ref = nn.TransformerEncoderLayer(d_model=D, nhead=H, dim_feedforward=FF, dropout=0.0, batch_first=True)
ref.eval()

# PyTorch stores Linear weights as (out, in) and computes x @ W.T, so transpose them.
# Its attention packs W_q, W_k, W_v into one (3D, D) matrix.
t = lambda w: w.detach().numpy().astype(np.float64)
Wqkv, bqkv = t(ref.self_attn.in_proj_weight), t(ref.self_attn.in_proj_bias)
p = {
    "Wq": Wqkv[:D].T, "Wk": Wqkv[D:2 * D].T, "Wv": Wqkv[2 * D:].T,
    "bq": bqkv[:D], "bk": bqkv[D:2 * D], "bv": bqkv[2 * D:],
    "Wo": t(ref.self_attn.out_proj.weight).T, "bo": t(ref.self_attn.out_proj.bias),
    "W1": t(ref.linear1.weight).T, "c1": t(ref.linear1.bias),
    "W2": t(ref.linear2.weight).T, "c2": t(ref.linear2.bias),
    "g1": t(ref.norm1.weight), "b1": t(ref.norm1.bias),
    "g2": t(ref.norm2.weight), "b2": t(ref.norm2.bias),
}
for name in ["Wq", "Wk", "Wv", "Wo", "W1", "W2"]:
    print(f"  {name:3s} {str(p[name].shape):9s}", end="")
print()
n_params = sum(v.size for v in p.values())
print(f"  total weights in one block: {n_params}  (and the same count for 5 tokens or 5,000)")

x = rng.normal(size=(T, D))
print("\nForward pass by hand:")
ours, A = block(x, p, verbose=True)
with torch.no_grad():
    theirs = ref(torch.tensor(x, dtype=torch.float32)[None])[0].numpy()
print(f"\nNumPy block == nn.TransformerEncoderLayer ?  {np.allclose(ours, theirs, atol=1e-5)}"
      f"   (max diff {np.abs(ours - theirs).max():.1e})")

ours_c, A_c = block(x, p, causal=True)
mask = nn.Transformer.generate_square_subsequent_mask(T)
with torch.no_grad():
    theirs_c = ref(torch.tensor(x, dtype=torch.float32)[None], src_mask=mask)[0].numpy()
print(f"Same with a causal mask?                     {np.allclose(ours_c, theirs_c, atol=1e-5)}"
      f"   (max diff {np.abs(ours_c - theirs_c).max():.1e})")

print("\nHead 1's attention map with the causal mask (rows = token asking, cols = token looked at):")
print(A_c[0])
print("Random weights, so the pattern means nothing yet: training shapes it.")
print("Every row sums to 1, and everything above the diagonal is 0 (no peeking ahead).")

# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("Why the pieces are there")
print("=" * 72)
print("""* Multiple heads: each head has its own small W_q, W_k, W_v (here 4 heads of width 4),
  so different heads can look for different things at the same time.
* Residual (x + ...): each sub-layer only has to learn a CHANGE to x, and gradients
  have a direct path back through the addition. This is what lets models stack
  dozens of blocks.
* LayerNorm: keeps each token's vector at a steady scale from block to block.
  (This is the original "post-norm" order. Most modern models normalise first,
  x + Attention(LayerNorm(x)), which trains more easily when deep;
  transformer_pytorch.py uses that "pre-norm" order.)
* Feed-forward: attention only MIXES values (a weighted average). The per-token
  MLP is where new features are computed.""")

# The permutation property from attention_step_by_step.py holds for a whole block too
perm = rng.permutation(T)
out_p, _ = block(x[perm], p)
print(f"\nShuffle the tokens -> outputs shuffled the same way (order-blind)?  {np.allclose(out_p, ours[perm])}")
print("So a model adds positional encodings to the token embeddings before the first block.")
