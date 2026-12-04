# 02 · Convolutional Neural Network (CNN)

A CNN replaces the fully connected layer with **small filters that slide over the input**.

* **Local connectivity:** each output looks at a small patch (e.g. 3×3), not the whole image.
* **Weight sharing:** the same filter is used at every position, so a "vertical line" detector works anywhere.
* **Hierarchy:** stacked conv layers + pooling see larger and larger regions (edges → shapes → objects).

```
image (1×16×16)
  → Conv 3×3, 8 filters → ReLU → MaxPool      (8×8×8)    "where are edges/lines?"
  → Conv 3×3, 16 filters → ReLU → GlobalMax   (16)       "was this pattern anywhere?"
  → Linear → class                                        a tiny FFN head
```

## Files

| File | What it shows |
|---|---|
| `conv_by_hand.py` | A convolution computed with two for-loops on a 6×6 image with an edge filter, checked against `F.conv2d` |
| `cnn_pytorch.py` | Shapes at random positions: a CNN (~1.3k params) vs an MLP (~16.6k params) trained on the same 300 images. The CNN generalises to new positions; the MLP memorises its training images. Also plots the learned filters |

## The key result

```
CNN: train acc 100%   test acc ~100%
MLP: train acc 100%   test acc ~45%
```

Both fit the training set perfectly. Only the CNN learned "a horizontal bar is a horizontal bar wherever it is", because that assumption is built into its architecture. This kind of built-in assumption is called an **inductive bias**. Choosing an architecture mostly means choosing the right inductive bias for your data: none (FFN), space (CNN) or time (RNN).
