"""
RNN, step by step, with NO training.

The goal of this file is to make the recurrence concrete. We hand-pick the
weights so you can predict what the network does, then print the hidden state
at every time step.

The whole RNN is one line, applied repeatedly:

    h_t = tanh( W_x @ x_t  +  W_h @ h_{t-1}  +  b )

  x_t      : the input at time t
  h_{t-1}  : the hidden state from the previous step (the "memory")
  h_t      : the new hidden state
  W_x, W_h, b are the SAME at every time step (weight sharing across time)

Run:  python 03_rnn/rnn_step_by_step.py
"""

import numpy as np

np.set_printoptions(precision=3, suppress=True)


def rnn_cell(x_t, h_prev, W_x, W_h, b):
    """One time step. This is the entire RNN."""
    return np.tanh(W_x @ x_t + W_h @ h_prev + b)


def run(xs, W_x, W_h, b, title):
    """Loop the cell over a sequence and print a table of what happens."""
    print(f"\n=== {title} ===")
    print(f"W_x={W_x.ravel()}  W_h={W_h.ravel()}  b={b.ravel()}")
    print(f"{'t':>3} | {'x_t':>6} | {'W_x x_t':>8} | {'W_h h_prev':>10} | {'h_t':>7}")
    print("-" * 47)
    h = np.zeros((W_h.shape[0], 1))  # h_0 = 0: the network starts with an empty memory
    hs = []
    for t, x in enumerate(xs):
        x_t = np.array([[x]])
        from_input = (W_x @ x_t).item()
        from_memory = (W_h @ h).item()
        h = rnn_cell(x_t, h, W_x, W_h, b)
        hs.append(h.item())
        print(f"{t:>3} | {x:>6.2f} | {from_input:>8.3f} | {from_memory:>10.3f} | {h.item():>7.3f}")
    return hs


# ---------------------------------------------------------------------------
# Demo 1: memory. A single "spike" at t=0, then zeros.
# Hidden size 1, so every number is a scalar and easy to follow.
# ---------------------------------------------------------------------------
spike = [1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
W_x = np.array([[1.0]])
b = np.array([[0.0]])

# W_h = 0: no recurrence. Each output depends ONLY on the current input.
# This is just a feed-forward network applied to each time step separately.
run(spike, W_x, np.array([[0.0]]), b,
    "Demo 1a: W_h = 0  ->  no memory (an FFN applied per time step)")

# W_h = 0.9: the previous hidden state leaks into the next one.
# The spike at t=0 is still visible many steps later, fading slowly.
run(spike, W_x, np.array([[0.9]]), b,
    "Demo 1b: W_h = 0.9  ->  the spike is REMEMBERED and fades slowly")

# W_h = 0.3: memory exists but vanishes fast. This is a preview of the
# "vanishing gradient" problem: information from far back gets multiplied
# by W_h (and by tanh' <= 1) at every step, so it shrinks geometrically.
run(spike, W_x, np.array([[0.3]]), b,
    "Demo 1c: W_h = 0.3  ->  short memory, the spike is forgotten quickly")

# ---------------------------------------------------------------------------
# Demo 2: order matters. Same numbers, different order, different final state.
# An FFN that receives just a "bag" of inputs could not tell these apart.
# ---------------------------------------------------------------------------
W_h = np.array([[0.5]])
a = run([1.0, 0.0, 0.0, -1.0], W_x, W_h, b, "Demo 2a: sequence [1, 0, 0, -1]")
c = run([-1.0, 0.0, 0.0, 1.0], W_x, W_h, b, "Demo 2b: sequence [-1, 0, 0, 1]  (same values, reversed)")
print(f"\nFinal hidden state 2a = {a[-1]:.3f}, 2b = {c[-1]:.3f}  -> the RNN knows the order.")

# ---------------------------------------------------------------------------
# Demo 3: real shapes. Batches, multi-dim inputs and hidden states.
# This is exactly what nn.RNN does internally (see rnn_pytorch.py).
# ---------------------------------------------------------------------------
print("\n=== Demo 3: shapes with a batch ===")
rng = np.random.default_rng(0)
batch, seq_len, input_size, hidden_size = 4, 6, 3, 5

X = rng.normal(size=(batch, seq_len, input_size))       # (B, T, input)
W_x = rng.normal(scale=0.5, size=(hidden_size, input_size))
W_h = rng.normal(scale=0.5, size=(hidden_size, hidden_size))
b = np.zeros(hidden_size)

h = np.zeros((batch, hidden_size))                      # (B, hidden)
all_h = []
for t in range(seq_len):
    x_t = X[:, t, :]                                     # (B, input)  one time step for every sequence in the batch
    h = np.tanh(x_t @ W_x.T + h @ W_h.T + b)             # (B, hidden)
    all_h.append(h)
H = np.stack(all_h, axis=1)                              # (B, T, hidden)

print(f"input X      : {X.shape}  (batch, time, features)")
print(f"W_x          : {W_x.shape}  (hidden, input)  <- shared by all time steps")
print(f"W_h          : {W_h.shape}  (hidden, hidden) <- shared by all time steps")
print(f"all hidden H : {H.shape}  (batch, time, hidden)  <- use for many-to-many tasks")
print(f"last hidden  : {h.shape}  (batch, hidden)        <- use for many-to-one tasks")
n_params = W_x.size + W_h.size + b.size
print(f"parameter count = {n_params}, the same whether the sequence has 6 steps or 6000.")
