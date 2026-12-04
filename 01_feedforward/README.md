# 01 · Feed-forward network (MLP)

Data flows one way: input → hidden layers → output. Each layer is `activation(x @ W + b)`.

```
x (2) ──▶ Linear(2→64) ──▶ ReLU ──▶ Linear(64→3) ──▶ softmax ──▶ class
```

* **Fully connected:** every input connects to every hidden unit.
* **No notion of space or order:** the input is just a vector. Shuffle the features consistently and it learns just as well.
* **Why the non-linearity matters:** without ReLU, two linear layers collapse into one linear layer, which can only draw straight decision boundaries. `ffn_numpy.py` shows this: a linear model gets about 55% on the spirals, while the MLP gets over 99%.

## Training in four steps (the same for every architecture in this repo)

1. **Forward:** compute predictions.
2. **Loss:** measure how wrong they are (cross-entropy for classification, MSE for regression).
3. **Backward:** use the chain rule to get `∂loss/∂W` for every weight.
4. **Step:** `W -= lr * ∂loss/∂W`.

## Files

| File | What it shows |
|---|---|
| `ffn_numpy.py` | MLP from scratch with hand-written backprop on 3-class spirals, plus a decision-region plot |
| `ffn_pytorch.py` | The same model in PyTorch: `nn.Linear`, autograd and an optimiser replace the hand-written parts |
