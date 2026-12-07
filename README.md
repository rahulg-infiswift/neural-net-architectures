# Neural network architectures, from scratch

Small, runnable examples for learning how the core neural network architectures work. Each one is built from scratch in NumPy first, then in PyTorch, and trained on generated dummy data. Nothing needs downloading, and everything runs on a laptop CPU in seconds.

| # | Architecture | Built-in assumption | Dummy task |
|---|---|---|---|
| [00](00_training_basics/) | *training loop* | | samples, batches, steps, epochs; why one update per batch |
| [01](01_feedforward/) | Feed-forward (MLP) | none: input is a flat vector | classify 2D spiral points |
| [02](02_cnn/) | Convolutional (CNN) | **space**: local patterns repeat anywhere | find bars/diagonals at random positions in images |
| [03](03_rnn/) | Recurrent (RNN, LSTM) | **time**: order matters, carry a memory | predict / classify waves, remember across long gaps |
| [04](04_transformer/) | Transformer | **none built in**: every token attends to every other; positions are added | reverse digit sequences, remember across long gaps |

## Interactive explainers

Open these in the browser:

* [Batches, steps and epochs](https://rahulg-infiswift.github.io/neural-net-architectures/00_training_basics/training_basics_explained.html): one update per batch, watched on a loss bowl
* [CNN filters](https://rahulg-infiswift.github.io/neural-net-architectures/02_cnn/cnn_explained.html): a 3×3 filter sliding over an image, and why weight sharing generalises
* [RNN weights](https://rahulg-infiswift.github.io/neural-net-architectures/03_rnn/rnn_weights_explained.html): the FFN you know plus one extra weight matrix, stepped through time
* [Transformer attention](https://rahulg-infiswift.github.io/neural-net-architectures/04_transformer/transformer_explained.html): queries, keys and values on a 4-word sentence, and a trained model's real attention maps

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Run any script from the repo root. Plots are saved to `outputs/`.

```bash
python 00_training_basics/batching_numpy.py
python 00_training_basics/batching_pytorch.py

python 01_feedforward/ffn_numpy.py
python 01_feedforward/ffn_pytorch.py

python 02_cnn/conv_by_hand.py
python 02_cnn/cnn_pytorch.py

python 03_rnn/rnn_step_by_step.py
python 03_rnn/rnn_numpy.py
python 03_rnn/rnn_pytorch.py
python 03_rnn/lstm_vs_rnn.py

python 04_transformer/attention_step_by_step.py
python 04_transformer/transformer_numpy.py
python 04_transformer/transformer_pytorch.py
python 04_transformer/transformer_vs_lstm.py
```

## How the three relate

* **FFN:** `y = f(x)`. A fixed-size vector in, a vector out.
* **CNN:** the same small FFN (a filter) applied at **every position in space**, sharing weights.
* **RNN:** the same small FFN (the cell) applied at **every step in time**, sharing weights *and* passing a hidden state forward.
* **Transformer:** every token takes a weighted average over **all** the tokens (attention), then goes through the same small FFN. No state is passed along, so the whole sequence is processed at once.

All three are trained the same way: forward → loss → backprop → gradient step, one step per batch. [00_training_basics](00_training_basics/) covers that loop.
