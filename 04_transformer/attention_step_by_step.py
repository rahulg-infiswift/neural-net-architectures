"""
Self-attention, step by step, with hand-set weights on a 4-word sentence.

Every token asks a question (query), advertises what it contains (key) and
offers some content (value). Each token's output is a weighted average of
ALL tokens' values, weighted by how well its query matches their keys:

    scores  = Q @ K.T / sqrt(d)        how well each query matches each key
    weights = softmax(scores)          each row sums to 1
    output  = weights @ V              a weighted average of the values

No hidden state is passed along, and no step waits for the previous one:
every token looks at every other token directly, in one matrix multiply.

Run:  python 04_transformer/attention_step_by_step.py
"""

import numpy as np

np.set_printoptions(precision=2, suppress=True)

words = ["the", "cat", "sat", "it"]
# Hand-made 3-number embeddings: [is_noun, is_verb, is_pronoun]
X = np.array([
    [0, 0, 0],   # the
    [1, 0, 0],   # cat
    [0, 1, 0],   # sat
    [0, 0, 1],   # it
], dtype=float)
d = X.shape[1]

# W_q: what each token LOOKS FOR. Rows = input feature, columns = query feature.
#   a verb looks for a noun (its subject), a pronoun looks hard for a noun.
W_q = np.array([
    [0, 0, 0],   # is_noun    -> nouns ask nothing in particular
    [2, 0, 0],   # is_verb    -> "find me a noun" (moderately)
    [4, 0, 0],   # is_pronoun -> "find me a noun" (strongly)
], dtype=float)
W_k = np.eye(d)  # key = "what I am": just the token's own features
W_v = np.eye(d)  # value = "what I pass on": also just its features

Q, K, V = X @ W_q, X @ W_k, X @ W_v


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def show(title, M, rows=words, cols=words):
    print(title)
    print("          " + "".join(f"{c:>8s}" for c in cols))
    for r, row in zip(rows, M):
        print(f"  {r:>6s}  " + "".join(f"{v:8.2f}" for v in row))
    print()


print("=" * 70)
print("DEMO 1: one token. What does 'it' attend to?")
print("=" * 70)
q = Q[3]
print(f"query of 'it'  q = x_it @ W_q = {q}    ('I am looking for a noun')")
raw = K @ q
print(f"q · k for each word        = {raw}   (only 'cat' has is_noun = 1)")
scaled = raw / np.sqrt(d)
print(f"divided by sqrt(d) = {np.sqrt(d):.2f}    = {scaled}")
w = softmax(scaled)
print(f"softmax -> weights         = {w}   (sum = {w.sum():.0f})")
out = w @ V
print(f"output = Σ weight × value  = {out}")
print("""
'it' now carries mostly the features of 'cat'. That is attention resolving
what a pronoun refers to, in a single step, however far back 'cat' was.
Dividing by sqrt(d) keeps the scores from growing with the vector size,
which would make softmax pick one word and stop learning.
""")

print("=" * 70)
print("DEMO 2: every token at once, as matrices")
print("=" * 70)
scores = Q @ K.T / np.sqrt(d)
A = softmax(scores)
show("Attention weights A = softmax(Q Kᵀ / √d)   rows = who is asking, cols = who is looked at", A)
print("Each row sums to 1. Reading the rows:")
print("  'the' and 'cat' have empty queries, so all scores are 0 and they spread evenly (0.25 each).")
print("  'sat' leans towards 'cat' (its subject). 'it' leans strongly towards 'cat'.\n")
print(f"Shapes: X {X.shape} -> Q, K, V {Q.shape} -> A {A.shape} (T × T) -> output {(A @ V).shape}")
print("The T × T attention matrix is why cost grows with the square of the sequence length.\n")

print("=" * 70)
print("DEMO 3: causal mask, for generating text left to right")
print("=" * 70)
mask = np.triu(np.ones((4, 4), dtype=bool), k=1)       # True above the diagonal = the future
masked = np.where(mask, -np.inf, scores)                # -inf becomes weight 0 after softmax
show("Causal attention weights (a token may not look at later tokens)", softmax(masked))
print("""A language model predicts the next word, so during training it must not see it.
Setting future scores to -inf gives them weight 0. 'the' can only attend to itself;
'it' can still see everything before it.
""")

print("=" * 70)
print("DEMO 4: attention alone does not know the word order")
print("=" * 70)
perm = [3, 2, 1, 0]                                     # reverse the sentence
out = softmax(Q @ K.T / np.sqrt(d)) @ V
Xp = X[perm]
Qp, Kp, Vp = Xp @ W_q, Xp @ W_k, Xp @ W_v
out_p = softmax(Qp @ Kp.T / np.sqrt(d)) @ Vp
print(f"Reverse the input. Is the output just the old output, reversed?  {np.allclose(out_p, out[perm])}")
print("""Every token sees a SET of other tokens: shuffle them and each token gets exactly
the same result, just at a different place. So "dog bites man" and "man bites dog" give each word the same output.
An RNN gets order for free because it reads one step at a time; a transformer
must be TOLD the positions. The fix is a positional encoding added to each embedding:""")


def positional_encoding(T, d):
    """The sinusoidal encoding from 'Attention Is All You Need' (2017)."""
    pos = np.arange(T)[:, None]
    i = np.arange(d)[None, :]
    angle = pos / 10000 ** (2 * (i // 2) / d)
    return np.where(i % 2 == 0, np.sin(angle), np.cos(angle))


P = positional_encoding(4, d)
show("Positional encoding (one row per position, added to the embedding)", P, rows=["pos 0", "pos 1", "pos 2", "pos 3"], cols=["dim 0", "dim 1", "dim 2"])
Xe, Xep = X + P, X[perm] + P                            # positions stay 0..3, the words move
att = lambda Z: softmax((Z @ W_q) @ (Z @ W_k).T / np.sqrt(d)) @ (Z @ W_v)
print(f"With positions added, reversed input -> reversed output?  {np.allclose(att(Xep), att(Xe)[perm])}")
print("Now the same word at a different position looks different, so order matters.\n")

print("=" * 70)
print("DEMO 5: the weights do not depend on the sequence length")
print("=" * 70)
print(f"W_q, W_k, W_v: 3 × ({d}×{d}) = {3 * d * d} weights, for 4 tokens or 4,000.")
print("Like an RNN, a transformer shares its weights across positions.")
print("Unlike an RNN, it has no chain from step to step: every pair of tokens is")
print("connected directly, so the path between any two tokens is 1 step, not up to T.")
print("That is why long-range dependencies are easy for it (see transformer_vs_lstm.py).")
print("In a real model, W_q, W_k, W_v are LEARNED, like every other weight.")
