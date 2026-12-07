# 00 · Training basics: samples, batches, steps, epochs

Every architecture in this repo is trained with the same loop. This folder explains that loop on its own, before any architecture details.

## Vocabulary

| Term | Meaning |
|---|---|
| **sample** | one training example: one point, one image, one whole sequence |
| **batch** | the `B` samples used for one weight update |
| **step** (iteration) | one update: forward on the batch → mean loss → backward → `W -= lr * grad` |
| **epoch** | one pass over the whole training set = `ceil(N / B)` steps, reshuffled each time |
| **learning rate** (`lr`) | how far each step moves the weights |

```
for epoch in range(E):              # E passes over the data
    shuffle the N samples
    for each batch of B samples:    # ceil(N/B) steps
        loss = mean of the B losses # all B use the SAME weights
        grad = d(loss)/dW
        W   -= lr * grad            # ONE update per batch
```

## One update per batch, not per sample

With `B = 32`, the weights move **once**, not 32 times. All 32 samples go through the same weights, their losses are **averaged**, and one gradient step is taken.

The average works because the gradient of a mean is the mean of the gradients. `batching_numpy.py` checks this: one backward pass on the mean loss and 32 separate backward passes, averaged, agree to about `1e-17`. Using the **sum** instead makes the gradient 32× bigger, so the learning rate would have to change whenever `B` did. That is why `nn.CrossEntropyLoss` and `nn.MSELoss` default to `reduction='mean'`.

## Three ways to pick B

| Name | B | Updates per epoch | Character |
|---|---|---|---|
| (full-batch) gradient descent | N | 1 | exact gradient, very few updates, needs the whole dataset in memory |
| stochastic gradient descent (SGD) | 1 | N | many noisy updates, small `lr`, slow (no parallelism) |
| mini-batch SGD | 16–512 | ceil(N/B) | the usual choice: averaged but still noisy, runs as one matrix multiply |

"Stochastic" means the gradient comes from a random subset, so it is a noisy estimate of the true full-data gradient. In practice "SGD" now usually means mini-batch SGD.

Result from `batching_numpy.py` (same MLP, same data, 100 epochs each):

```
method               B    lr  steps/epoch  total updates  final loss  accuracy
full-batch GD      600  1.00            1            100      0.2896    92.50%
mini-batch B=32     32  0.50           19           1900      0.0548    98.67%
SGD B=1              1  0.05          600          60000      0.0386    98.17%
```

`outputs/batching_loss_curves.png` shows the trade-off from both sides:

* **Per epoch** (same data seen), smaller batches win, because they make many more updates.
* **Per update**, full-batch is the most efficient, because each step is exact. It just gets very few of them.

## Shuffling: FFN vs RNN

* **FFN:** a sample is one vector, and samples are independent. Shuffle them freely.
* **RNN:** a sample is a whole **sequence**, and a batch has shape `(B, T, F)`. Shuffle **along B** (which sequences go together); never along **T** (the steps inside a sequence). `batching_pytorch.py` trains an RNN to tell rising from falling sequences (100%), then scrambles the time steps of the same data: accuracy drops to about 50%, a coin flip.
* The hidden state `h` starts at zero for every batch. Sequences in a batch are processed in parallel, each with its own `h`.

## Visual explainer

**[Open the interactive page](https://rahulg-infiswift.github.io/neural-net-architectures/00_training_basics/training_basics_explained.html)** (hosted on GitHub Pages). The source is [`training_basics_explained.html`](training_basics_explained.html); to use it offline, open that file in a browser. It covers:

* a two-weight model (`y = w·x + b`) fitted to 24 points, stepped one batch at a time: the shuffled sample order cut into batches, the batch's points on the data, and the weights' path down the loss bowl (one dot per update)
* the per-sample gradients for the current batch, their mean, and the single update made from it
* batch sizes 1, 4, 8 and 24 with the same `lr`, so you can compare the smooth full-batch path with the zigzag of B = 1, and a **sum** switch that makes B = 24 blow up
* `(B, F)` vs `(B, T, F)` batches: shuffle along B, or along T and watch rising vs falling disappear

## Files

| File | What it shows |
|---|---|
| `batching_numpy.py` | Proof of "one update from the average gradient", a step-by-step trace of one epoch (19 steps, last batch 24), then full-batch vs B=1 vs B=32 with a loss-curve plot |
| `batching_pytorch.py` | The same loop with `Dataset`/`DataLoader`, why `zero_grad()` exists, then `(B, T, F)` batches for an RNN and what happens if you shuffle time |

## Things to try

* In `batching_numpy.py`, give all three runs the same `lr` (for example 0.5). How does B = 1 cope with a step size tuned for averaged gradients? (Its loss jumps around much more and ends higher.)
* Try `B = 128` or `B = 8`, and compare updates per epoch and final loss.
* In `batching_pytorch.py`, set `drop_last=True` and check `len(loader)`.
