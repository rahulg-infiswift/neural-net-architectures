# 04 · Transformer

## The one-sentence idea

A transformer lets **every token look directly at every other token** and take a weighted average of what it finds. That operation is called **attention**. Then each token is passed through an ordinary MLP. Stack that block a few times.

```
scores  = Q Kᵀ / √d          how well each token's question matches each token's label
weights = softmax(scores)    each row sums to 1
output  = weights · V        a weighted average of the tokens' contents
```

| Symbol | Made from | Meaning |
|---|---|---|
| `Q` (query) | `X · W_q` | what each token is **looking for** |
| `K` (key) | `X · W_k` | what each token **contains**, as a label to be matched |
| `V` (value) | `X · W_v` | what each token **passes on** if it is attended to |

`W_q`, `W_k`, `W_v` are learned like any other weight, and shared by every position. [`attention_step_by_step.py`](attention_step_by_step.py) sets them by hand so that in "the cat sat it", the word "it" puts 77% of its attention on "cat".

## Compared with the RNN

| | RNN / LSTM | Transformer |
|---|---|---|
| How tokens share information | a hidden state passed from step to step | attention: every token reads every other token directly |
| Path from token 1 to token 100 | 99 steps (the gradient fades along it) | 1 step |
| Training on a sequence | one step after another | all positions at once (parallel) |
| Knows the order? | yes, from reading in order | **no**: positions have to be added to the input |
| Cost as length T grows | grows like T | grows like T², because of the T × T attention matrix |

[`transformer_vs_lstm.py`](transformer_vs_lstm.py) runs the "remember the first value" task from `03_rnn`:

```
'Remember the first value': accuracy per seed (50% = guessing)

  gap | RNN               | LSTM              | Transformer
   20 |  100%  100%  100% |  100%  100%  100% |  100%  100%  100%
   50 |   50%  100%   51% |  100%  100%  100% |  100%  100%  100%
  100 |   52%   25%   51% |  100%   50%  100% |  100%  100%  100%
```

## One block

```
x ──▶ LayerNorm ──▶ multi-head attention ──(+)──▶ LayerNorm ──▶ MLP ──(+)──▶ next block
 └───────────────────────────────────────────┘ └─────────────────────────┘
          residual: add the input back                residual
```

* **Multi-head attention:** the width is split into several heads, each with its own small `W_q`, `W_k`, `W_v`. Different heads can look for different things at once. Their outputs are glued back together and mixed by `W_o`.
* **MLP:** the network from `01_feedforward`, applied to each token separately with the same weights. Attention only *mixes* information between tokens; the MLP *computes* new features from it.
* **Residual connections (`x + …`):** each sub-layer learns a change to `x`, and gradients get a direct path back. This is what lets transformers be dozens of blocks deep.
* **LayerNorm:** keeps each token's vector at a steady scale. The original paper normalised after the addition ("post-norm", what `nn.TransformerEncoderLayer` does by default); most modern models normalise before ("pre-norm", as in `transformer_pytorch.py`).

[`transformer_numpy.py`](transformer_numpy.py) writes a whole block in NumPy, copies the weights out of `nn.TransformerEncoderLayer`, and checks that both give the same output (difference about 3e-7).

## Positions and masks

* **Positional encoding.** Attention treats its input as a *set*: shuffle the tokens and every output is the same, only shuffled. So a position vector is added to each token's embedding. It can be fixed sine waves (the 2017 paper, shown in `attention_step_by_step.py`) or learned (`nn.Embedding(max_len, d)`, used in `transformer_pytorch.py`).
* **Causal mask.** A model that generates text predicts the next token, so during training it must not see the future. Scores above the diagonal are set to −∞, so after softmax their weight is 0. This is what makes it a "decoder" or GPT-style model. Without the mask (an "encoder", like BERT), every token sees the whole sequence.

## The trained model

[`transformer_pytorch.py`](transformer_pytorch.py) trains a 2-block, 4-head, 100k-parameter GPT-style model to reverse 8 random digits:

```
input:  3 1 4 1 5 9 2 6 | 6 2 9 5 1 4 1 3
                          └── written one token at a time ──┘
```

It reaches 100% on 1,000 sequences it has never seen (there are 10⁸ possible ones) in about 10 seconds. `outputs/transformer_attention.png` shows how: in the answer rows, the attention maps form a diagonal running back from the separator. When writing the k-th output digit, the model looks straight at input position 8 − k.

## Where transformers stand today

They are the architecture behind almost all large language models and most modern vision and speech models, because they train in parallel on huge datasets and handle long-range dependencies well. The T² cost of attention is their main limit, and a lot of current research is about reducing it.

## Visual explainer

**[Open the interactive page](https://rahulg-infiswift.github.io/neural-net-architectures/04_transformer/transformer_explained.html)** (hosted on GitHub Pages). The source is [`transformer_explained.html`](transformer_explained.html); to use it offline, open that file in a browser. It covers:

* attention on "the cat sat it": click a word to see who it listens to, with the query, the scores, the softmax and the weighted sum written out; sliders change how hard a word looks, and a switch turns on the causal mask
* order blindness: reverse the sentence and every word's output stays the same until positional encoding is added
* path length: an RNN chain vs one attention hop, with the T vs T² cost and the measured results from `transformer_vs_lstm.py`
* one block (attention, MLP, residuals, LayerNorm) and multi-head splitting
* the real attention maps of the trained digit-reversal model, all 8 heads, with the copying diagonal

## Run order

| # | File | What you will see |
|---|---|---|
| 1 | `attention_step_by_step.py` | Attention on 4 words with hand-set weights: one query, the full matrix, the causal mask, order blindness, positional encoding |
| 2 | `transformer_numpy.py` | A full block from scratch (multi-head attention, residuals, LayerNorm, MLP), proven equal to PyTorch's |
| 3 | `transformer_pytorch.py` | A tiny GPT trained to reverse digits, generating one token at a time, with attention maps |
| 4 | `transformer_vs_lstm.py` | RNN vs LSTM vs Transformer on the long-memory task from `03_rnn` (about 1.5 minutes) |

## Things to try

* In `attention_step_by_step.py`, change the pronoun's row of `W_q` from 4 to 10. What happens to the weights? Then to 0.5.
* In `transformer_pytorch.py`, set `HEADS, LAYERS` to `1, 1`. It still gets 100%: reversing needs only one "look back at position 8 − k" step. Harder tasks need more heads and blocks.
* Then put them back and delete `+ self.pos(...)` from `forward`. Accuracy drops from 100% to about 41% of sequences fully right (70% of digits). It does not fall to zero, because the causal mask leaks some position information: token k can see exactly k tokens, so the model can partly count.
* In `transformer_vs_lstm.py`, try a gap of 500. Note the time per run as well as the accuracy.
