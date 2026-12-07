# 03 · Recurrent Neural Networks (RNN)

## The one-sentence idea

An RNN is **one small neural network applied again and again along a sequence, which passes a note (the hidden state) to itself at each step.**

```
h_t = tanh( W_x · x_t  +  W_h · h_{t-1}  +  b )
y_t = W_y · h_t + b_y                      (optional output at each step)
```

That is the whole thing. Everything else follows from this loop.

| Symbol | Meaning |
|---|---|
| `x_t` | the input at time step `t` (a number, a word vector, an audio frame, a sensor reading…) |
| `h_{t-1}` | the hidden state from the previous step: the network's **memory** so far |
| `h_t` | the updated memory after also seeing `x_t` |
| `W_x, W_h, b` | the weights, **the same at every time step** |

## Why not just use an FFN?

An FFN maps one fixed-size vector to an output. Sequences cause it three problems:

1. **Variable length.** A sentence can have 5 or 50 words. An FFN needs a fixed input size.
2. **Order matters.** "dog bites man" and "man bites dog" contain the same words. In [`rnn_step_by_step.py`](rnn_step_by_step.py), Demo 2 feeds the same numbers in a different order and the RNN ends up in a different final state.
3. **Context.** In [`rnn_numpy.py`](rnn_numpy.py) the network sees a sine wave value of 0.5. Is it about to go up or down? You can't tell from one value. You need to remember the previous ones.

An RNN solves all three by reading **one step at a time** and carrying what it has learned so far in `h`.

## Unrolling: an RNN is a deep FFN with shared weights

Draw the loop once per time step and it becomes a feed-forward network that is as deep as the sequence is long:

```
         y_1          y_2          y_3          y_4
          ▲            ▲            ▲            ▲
          │ W_y        │ W_y        │ W_y        │ W_y
h_0 ──▶ [cell] ─h_1─▶ [cell] ─h_2─▶ [cell] ─h_3─▶ [cell] ─h_4─▶
          ▲    W_h     ▲    W_h     ▲    W_h     ▲
          │ W_x        │ W_x        │ W_x        │ W_x
         x_1          x_2          x_3          x_4

   every [cell] is the SAME network with the SAME weights
```

Two consequences:

* **Parameter count does not depend on sequence length.** It's the same 45 weights for 6 steps or 6000 (Demo 3).
* **Training = ordinary backprop on the unrolled graph.** This is called **backprop through time (BPTT)**. Because the weights are shared, their gradients from every step are **summed**. See `backward()` in [`rnn_numpy.py`](rnn_numpy.py): it's about 15 lines, and a numerical gradient check proves it is correct.

## Compared with a CNN

A CNN shares one filter **across space**: the same 3×3 filter slides over every position in an image.
An RNN shares one cell **across time**: the same cell runs at every time step.
Both rely on the same idea: *the same pattern can appear anywhere, so reuse the weights.*
The difference is that the RNN also passes a **state** forward, so step `t` can depend on everything before it, not only on a local window.

## The ways to wire it (pick the outputs you need)

```
many-to-one           many-to-many (same length)       one-to-many / seq2seq
x x x x → y           x x x x → y y y y                x → y y y y
classify a sequence   predict next value at each step   generate / translate
```

* **Many-to-one:** keep only the last hidden state and put a classifier on it. → [`rnn_pytorch.py`](rnn_pytorch.py) (sine / square / sawtooth)
* **Many-to-many:** produce an output at every step. → [`rnn_numpy.py`](rnn_numpy.py) (next value of a sine wave)
* **Generation:** feed the model's own output back in as the next input. → bottom plot of `rnn_numpy.py`. Notice how small errors accumulate and the wave drifts.

## The catch: vanishing (and exploding) gradients

During BPTT the gradient travelling from step `T` back to step `t` is multiplied by `W_h` and by `tanh'(·) ≤ 1` **once per step**:

```
∂h_T/∂h_t  =  Π_{k=t+1..T}  diag(tanh'(a_k)) · W_h
```

* If those factors are mostly < 1, the product shrinks **geometrically** and the gradient vanishes. The network cannot learn long-range dependencies.
* If they are > 1, it grows geometrically and the gradient explodes. This is fixed with **gradient clipping**, which every training loop here uses.

[`lstm_vs_rnn.py`](lstm_vs_rnn.py) measures this directly. For an untrained vanilla RNN, the sensitivity of the last step to an input 99 steps earlier is about **1e-22**, which is effectively zero.

## LSTM: a memory lane with gates

An LSTM adds a second state, the **cell state `c`**, and three gates (each a sigmoid between 0 and 1):

```
f = σ(…)   forget gate : how much of the old memory to keep
i = σ(…)   input gate  : how much new information to write
o = σ(…)   output gate : how much of the memory to expose as h
g = tanh(…)              the candidate new information

c_t = f ⊙ c_{t-1} + i ⊙ g          ← updated by ADDITION, not by squashing
h_t = o ⊙ tanh(c_t)
```

Because `c` is updated additively, `∂c_t/∂c_{t-1} = f`. When the forget gate is close to 1, gradients flow back through many steps almost unchanged. `lstm_vs_rnn.py` also shows a subtle point: **an LSTM with PyTorch's default initialisation vanishes too.** It only works well when the forget-gate bias starts positive ("remember by default"), which is common practice. A GRU is a lighter variant of the same idea with 2 gates.

## Where RNNs stand today

For most sequence tasks, **Transformers** have replaced RNNs. A Transformer looks at all time steps at once through attention, so there's no long multiplication chain and training parallelises across the sequence. RNNs and LSTMs are still useful on small devices and for streaming (one step at a time, constant memory), and they're the clearest way to understand sequence modelling before moving on to attention.

## Visual explainer: what each weight means

**[Open the interactive page](https://rahulg-infiswift.github.io/neural-net-architectures/03_rnn/rnn_weights_explained.html)** (hosted on GitHub Pages). The source is [`rnn_weights_explained.html`](rnn_weights_explained.html); to use it offline, open that file in a browser. It covers:

* the FFN and the RNN cell side by side at neuron level: **W_x = the FFN's W₁, W_y = its W₂, and W_h is the only new weight**
* an unrolled RNN you step through, showing the real sum each hidden neuron computes at every step
* a memory-strength slider: set W_h to 0 and the RNN becomes an FFN applied to each step separately
* why one RNN step is one ordinary dense layer on `[x_t ; h_{t-1}]`

## Run order

| # | File | What you will see |
|---|---|---|
| 1 | `rnn_step_by_step.py` | Hand-set weights, a table of `h_t` at each step: memory, forgetting, order, shapes |
| 2 | `rnn_numpy.py` | From-scratch RNN + BPTT + gradient check, learns sine-wave prediction, saves a plot |
| 3 | `rnn_pytorch.py` | `nn.RNN` proven equal to the hand loop, then sequence classification |
| 4 | `lstm_vs_rnn.py` | Vanishing gradients measured, RNN vs LSTM on a long-memory task |

## Things to try

* In `rnn_step_by_step.py`, set `W_h = 1.5` in Demo 1. What happens to `h`? (Hint: tanh saturates.)
* In `rnn_numpy.py`, set `hidden_size=2`. Can it still learn? What about removing the gradient clipping?
* In `rnn_pytorch.py`, replace `nn.RNN` with `nn.LSTM` or `nn.GRU` (an LSTM returns `(h, c)` as its state).
* In `lstm_vs_rnn.py`, raise the gap to 200 or train for more steps.
